"""PT1000 am Keysight 34460A/34461A, USB/VISA, Vierleiter-Widerstand.

Installation (in der vorhandenen Python-Umgebung):
    python -m pip install pyvisa pyvisa-py pyusb
Linux benoetigt ausserdem libusb und USB-Zugriffsrechte fuer den Benutzer.
USB-Geraete anzeigen:
    python keysight_pt1000.py --list
Einzelmessung (Ressource exakt aus --list uebernehmen):
    python keysight_pt1000.py 'USB0::...::INSTR'

Einbindung, z.B. als eit/drivers/keysight_pt1000.py:
    with KeysightPT1000(resource='USB0::...::INSTR') as sensor:
        result = sensor.read_or_error()

Eine Instanz fuer die ganze Messserie offen halten; keine Hintergrundmessung.
Jedes read() startet mit READ? eine neue Messung. Exklusive Nutzung des DMM:
keine gleichzeitige Bedienung/Umkonfiguration durch andere Programme.
Die bisherigen Aufrufer muessen Konstruktor/Import auf diese Klasse umstellen.
relative_humidity_percent ist immer None, damit das bisherige Schema erhalten
bleibt. timestamp ist die lokale Hostzeit mit Zeitzone nach Empfang des Werts.

PT1000: IEC-60751-Kennlinie (alpha = 0.00385), R0 = 1000 Ohm.
Rechenbereich -200 ... +850 Grad C; zulaessiger FUEHLERbereich laut Datenblatt
kann enger sein. R0 kann fuer einen kalibrierten Fuehler angepasst werden.
Vierleitertechnik kompensiert Leitungswiderstaende, nicht Eigenerwaermung.
Messstrom/thermische Ankopplung bei der Bewertung der Genauigkeit beachten.

SCPI: CONF:FRES 10000; FRES:NPLC 10; READ? (kein natives RTD-Kommando).
Kein FRES:ZERO:AUTO: fuer die Vierleitermessung nicht vorgesehen.
Kein *RST; die Klasse setzt Messfunktion, Bereich, Integration, Nullfunktion,
und Trigger. Diese Einstellungen werden nicht wiederhergestellt.
Nach einem Kommunikationsfehler ist die Sitzung gesperrt: Instanz schliessen
und neu anlegen, damit eine verspaetete Antwort nicht als frischer Wert gilt.

Quellen:
https://www.keysight.com/us/en/assets/9018-03876/service-manuals/9018-03876.pdf
https://www.ti.com/lit/pdf/sbaa275 (Abschnitt 1.1)
https://pyvisa.readthedocs.io/projects/pyvisa-py/en/latest/installation.html

Software/Umrechnung mit simuliertem VISA-Geraet getestet; kein Hardwaretest.
"""

from datetime import datetime
import math

A = 3.9083e-3
B = -5.775e-7
C = -4.183e-12


def _timestamp():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def _positive(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} muss endlich und positiv sein")
    return value


def resistance_to_temperature(resistance_ohm, r0_ohm=1000.0):
    """Invertiert die IEC-60751-Kennlinie, ohne NumPy/SciPy, Ergebnis in Grad C."""
    resistance = _positive(resistance_ohm, "resistance_ohm")
    r0 = _positive(r0_ohm, "r0_ohm")
    ratio = resistance / r0

    def curve(t):
        return 1 + A*t + B*t*t + (C*(t-100)*t**3 if t < 0 else 0)

    if not curve(-200) <= ratio <= curve(850):
        raise ValueError(
            f"Widerstand {resistance:g} Ohm ausserhalb der PT1000-Kennlinie "
            "(-200 bis +850 Grad C); Fuehler/Anschluss/Bereich pruefen"
        )
    if ratio >= 1:
        # Rationalisierte quadratische Loesung, stabil auch nahe 0 Grad C.
        return 2*(ratio-1) / (A + math.sqrt(A*A + 4*B*(ratio-1)))
    lo, hi = -200.0, 0.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if curve(mid) < ratio:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


class InstrumentError(RuntimeError):
    """SCPI-Fehler oder nicht verwendbare Geraetesitzung."""


class KeysightPT1000:
    """Schnittstelle analog EnvironmentSensor; resource ist eine VISA-Adresse.

    backend='@py': PyVISA-py; backend=None: installierte Standard-VISA-Library.
    timeout_s ist der Timeout pro VISA-Operation, keine Gesamtzeitgarantie.
    nplc: 0.02, 0.2, 1, 10 oder 100 (34460A/34461A).
    range_ohm: fester Bereich 100, 1000, 10000, ... 100000000 Ohm.
    Vorgabe 10000 Ohm deckt die gesamte PT1000-Kennlinie ab.
    """

    def __init__(self, resource, timeout_s=5.0, *, r0_ohm=1000.0,
                 nplc=10, range_ohm=10000, backend="@py"):
        if not isinstance(resource, str) or not resource.strip():
            raise ValueError("resource muss eine VISA-Adresse enthalten")
        self.timeout_s = _positive(timeout_s, "timeout_s")
        self.r0_ohm = _positive(r0_ohm, "r0_ohm")
        self.nplc = float(nplc)
        if self.nplc not in (0.02, 0.2, 1, 10, 100):
            raise ValueError("nplc muss 0.02, 0.2, 1, 10 oder 100 sein")
        self.range_ohm = float(range_ohm)
        if self.range_ohm not in (100, 1000, 10000, 100000, 1000000,
                                   10000000, 100000000):
            raise ValueError("Ungueltiger Widerstandsbereich")
        import pyvisa
        self._io_errors = (pyvisa.errors.VisaIOError, OSError)
        self.resource = resource.strip()
        self._rm = None
        self._instrument = None
        self._faulted = False
        self.idn = None
        try:
            self._rm = (pyvisa.ResourceManager() if backend is None
                        else pyvisa.ResourceManager(backend))
            self._instrument = self._rm.open_resource(self.resource)
            self._instrument.timeout = max(1, math.ceil(self.timeout_s*1000))
            self._instrument.read_termination = "\n"
            self._instrument.write_termination = "\n"
            self._instrument.clear()  # VISA device clear: alte Antworten entfernen
            self.idn = self._instrument.query("*IDN?").strip()
            fields = self.idn.split(",")
            if (len(fields) < 2 or fields[1].strip().upper() not in
                    ("34460A", "34461A") or not any(
                        name in fields[0].upper() for name in ("KEYSIGHT", "AGILENT"))):
                raise InstrumentError(f"Kein Keysight/Agilent 34460A/34461A: {self.idn}")
            # Vorbestehende Fehler erhalten statt sie mit *CLS zu verwerfen.
            self._check_errors("vor Konfiguration")
            for command in (
                "ABOR", f"CONF:FRES {self.range_ohm:g}",
                f"FRES:NPLC {self.nplc:g}", "FRES:NULL:STAT OFF",
                "TRIG:SOUR IMM", "TRIG:DEL:AUTO ON", "TRIG:COUN 1",
                "SAMP:COUN 1",
            ):
                self._instrument.write(command)
            self._check_errors("Konfiguration")
        except Exception:
            self.close()
            raise

    def _check_errors(self, context):
        errors = []
        for _ in range(32):
            reply = self._instrument.query("SYST:ERR?").strip()
            try:
                code = int(reply.split(",", 1)[0])
            except ValueError as exc:
                raise InstrumentError(f"Ungueltige SCPI-Fehlerantwort: {reply!r}") from exc
            if code == 0:
                break
            errors.append(reply)
        else:
            errors.append("Fehlerqueue nach 32 Abfragen nicht leer")
        if errors:
            raise InstrumentError(f"{context}: " + "; ".join(errors))

    def read(self):
        """Eine frische Widerstandsmessung und daraus die Temperatur liefern."""
        if self._instrument is None:
            raise InstrumentError("Verbindung ist geschlossen")
        if self._faulted:
            raise InstrumentError("VISA-Sitzung nach Fehler gesperrt; Instanz neu anlegen")
        try:
            raw = self._instrument.query("READ?").strip()
            self._check_errors("Messung")
        except self._io_errors + (InstrumentError,):
            self._faulted = True
            raise
        resistance = float(raw)
        # Keysight verwendet grosse Sentinelwerte fuer Overload, z.B. 9.9e37.
        if not math.isfinite(resistance) or abs(resistance) >= 1e30:
            raise ValueError("DMM meldet Overload/ungueltigen Wert; PT1000-Anschluss pruefen")
        temperature = resistance_to_temperature(resistance, self.r0_ohm)
        return {
            "status": "ok", "timestamp": _timestamp(),
            "temperature_c": temperature, "resistance_ohm": resistance,
            "relative_humidity_percent": None,
            "instrument_id": self.idn, "resource": self.resource,
            "r0_ohm": self.r0_ohm, "nplc": self.nplc,
            "range_ohm": self.range_ohm,
        }

    def read_or_error(self):
        """JSON-kompatibler Fehlerdatensatz statt Abbruch der EIT-Messserie."""
        try:
            return self.read()
        except self._io_errors + (InstrumentError, ValueError) as exc:
            return {
                "status": "error", "timestamp": _timestamp(),
                "temperature_c": None, "resistance_ohm": None,
                "relative_humidity_percent": None,
                "instrument_id": self.idn, "resource": self.resource,
                "error": f"{type(exc).__name__}: {exc}",
            }

    def close(self):
        """Verbindung schliessen; mehrfach aufrufbar, auch nach USB-Ausfall."""
        for attr in ("_instrument", "_rm"):
            obj = getattr(self, attr, None)
            setattr(self, attr, None)
            if obj is not None:
                try:
                    obj.close()
                except self._io_errors:
                    pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


def main():
    import argparse
    import json
    import pyvisa
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("resource", nargs="?")
    parser.add_argument("--list", action="store_true", help="USB-VISA-Ressourcen anzeigen")
    parser.add_argument("--backend", default="@py", help="@py oder default fuer System-VISA")
    args = parser.parse_args()
    backend = None if args.backend == "default" else args.backend
    if args.list:
        rm = pyvisa.ResourceManager() if backend is None else pyvisa.ResourceManager(backend)
        try:
            print(json.dumps(rm.list_resources("USB?*::INSTR"), indent=2))
        finally:
            rm.close()
        return
    if not args.resource:
        parser.error("VISA-Adresse angeben oder --list verwenden")
    with KeysightPT1000(args.resource, backend=backend) as sensor:
        result = sensor.read_or_error()
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        if result["status"] != "ok":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
