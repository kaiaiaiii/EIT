"""Recovered water-level protocol; original timing, bounded execution."""
import time
import serial

class WaterLevel:
    def __init__(self, port):
        if not port:
            raise ValueError('Set water_level.port explicitly')
        self.dev = serial.Serial(port,115200,timeout=1)
        try:
            time.sleep(2)
            self.dev.reset_input_buffer()
            if self.query('ping') != 'Water level':
                raise ConnectionError('Wrong water-level controller identity')
        except BaseException:
            self.dev.close()
            raise

    def query(self, command):
        self.dev.write((command+'\n').encode())
        answer = self.dev.readline().decode().strip()
        if not answer:
            raise TimeoutError(f'Water-level controller: no reply to {command}')
        return answer

    def sensor(self):
        value = self.query('sensor')
        if value not in ('0','1'):
            raise ValueError(f'Invalid water-level sensor response: {value!r}')
        return int(value)

    def openservo(self):
        return self.query('open80')

    def check_waterlevel(self, timeout=180):
        deadline = time.monotonic()+timeout
        def check():
            if time.monotonic() > deadline:
                raise TimeoutError('Water-level adjustment timed out')
        def pump_until(command, target):
            self.query(command)
            try:
                while self.sensor() != target:
                    check()
                    time.sleep(1)
            finally:
                self.query('pstop')
        try:
            self.openservo()
            time.sleep(25)
            initial = self.sensor()
            command, target, required = ('pin',1,20) if initial == 0 else ('pout',0,28)
            pump_until(command,target)
            stable = 0
            while stable < required:
                check()
                if self.sensor() == target:
                    stable += 1
                    time.sleep(1)
                else:
                    stable = 0
                    pump_until(command,target)
            if initial == 0:
                pump_until('pout',0)
            else:
                self.query('pout')
                for _ in range(10):
                    check()
                    time.sleep(1)
                self.query('pstop')
                time.sleep(14)
        finally:
            try:
                self.query('pstop')
            finally:
                self.query('open126')

    def close(self):
        try:
            self.query('pstop')
        finally:
            self.dev.close()
