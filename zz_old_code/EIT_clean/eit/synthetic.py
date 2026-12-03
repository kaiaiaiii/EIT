"""Deterministic electrical test signal, not a physical EIT forward model."""
import numpy as np


def make_scan(rate=25000, frequency=1000, perturbation=0.0):
    dwell = 0.12
    t = np.arange(int(round((0.2+16*dwell+0.2)*rate)))/rate
    voltage = np.zeros((len(t),16))
    expected = np.zeros((16,16,2))
    for ground in range(16):
        amplitude = 0.5+0.03*np.arange(16)+0.01*ground
        amplitude += perturbation*np.sin((np.arange(16)+1)*(ground+1)*0.17)
        amplitude[ground] = 0
        phase = 0.07*np.arange(16)
        active = (t >= 0.2+ground*dwell) & (t < 0.2+(ground+1)*dwell)
        voltage[active] = amplitude*np.cos(2*np.pi*frequency*t[active,None]+phase)
        expected[ground,:,0] = amplitude
        expected[ground,:,1] = (phase-phase[(ground+1)%16]+np.pi)%(2*np.pi)-np.pi
    return np.column_stack((t,voltage)), expected
