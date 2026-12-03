#!/usr/bin/python3
# -*- coding: utf-8 -*-

import serial
import serial.tools.list_ports

import time

######################################################
# Move this to the main Program to find all devices  #
# at the serial ports!                               #
######################################################

#find right port
#print len(serials)


#comports = serial.tools.list_ports.comports()
#for com in comports:
    #print (com.device, com.manufacturer)
    
    

class HM8150:
    def __init__(self, comport = None, verbose = True):
        
        self.verbose = verbose
        self.port = None    # Com port (e.g. "/dev/ttyUSB0")
        self.dev  = None    # connection to the device
        self.ID   = None
        self.is_remote = False  # set if device is in remote mode, buttons locked
        self.frequency = None
        self.amplitude = None
        
        available_ports = serial.tools.list_ports.comports()
        if comport == None:
            comports = [comport.device for comport in available_ports if comport.manufacturer == "HAMEG Instruments"]
        else:
            comports = [comport] # convert to list with one entry (for iteration)
        
        if self.verbose:
            print ("Available ports: {:}".format(comports))
            
        for port in comports:
            # try to open each port. if successful: try to read ID
            if verbose:
                print ("Testing: {}".format(port))
            
            
            try:
                self.dev = serial.Serial(port, 9600, timeout=1)
                
            except:
                if verbose:
                    print ("Problem opening {:s}".format(port))
                self.dev = None
                continue
            
            #self.query("RST")
            
            self.dev.write(("*IDN?\r").encode())
            ID = self.__readline().decode()
            
            if verbose:
                print (" ", ID)
            
            if not ID == None and "HM8150" in ID:
            #example ID: "HAMEG Instruments,HM8150,1.12": #HAMEG Instruments,HM8150,1.12
                self.port = port
                self.ID = ID
                break
            else:
                self.dev.close()
                self.dev = None
                self.is_remote = False
        
        # finally: Return success or not
        if not self.dev == None:
            print ("Frequency generator found: {:s}".format(self.port))
            self.remote()       # switch to remote control
        else:
            raise ConnectionError("HM8150 not found; set an explicit serial port.")
    
    
    ##########################################################
    # wrapper to make readline wait for "\r"
    # https://microeducate.tech/pyserial-2-6-specify-end-of-line-in-readline/
    def __readline(self):
        eol = b'\r'
        leneol = len(eol)
        line = bytearray()
        while True:
            c = self.dev.read(1)
            if c:
                line += c
                if line[-leneol:] == eol:
                    break
            else:
                break
        return bytes(line)
    
    
    ##########################################################
    # central communication routine to get data to and from device
    def query(self, command):
        if self.verbose:
            print("  HM8150 << {:s}".format(command))
        self.dev.write((command+"\r").encode())
        answer = None
        if command.endswith("?"):
            answer = self.__readline().decode().replace('\r','')
            if self.verbose:
                print("  HM8150 >> {:s}".format(answer))
        else:
            time.sleep(.1)
        return answer
            
          
    ##########################################################  
    # Destructor: return local control, close port
    def close(self):
        if self.dev is not None:
            try:
                self.disable()
                self.local()
            finally:
                self.dev.close()
                self.dev = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    ##########################################################
    # activate remote control (lock physical buttons)
    def remote(self):
        if self.is_remote == False:
            self.query("RM1")
        self.is_remote = True
        
        
    ##########################################################
    # return local operation (enable buttons)
    def local(self):
        if self.is_remote == True:
            self.query("RM0")
        self.is_remote = False
    
    
    ##########################################################
    # enable output
    def enable(self):
        self.query("OT1")
    
    
    ##########################################################
    # disable output
    def disable(self):
        self.query("OT0")
    
    

    ##########################################################
    # frequency generator read:
    def read(self):
        self.remote()
        
        #Read momentary frequency
        self.frequency = float(self.query("FRQ?").split(":")[1])
        
        #Read momentary voltage (amplitude)
        self.amplitude   = float(self.query("AMP?").split(":")[1])
        
        return self.frequency, self.amplitude


    ##########################################################
    # frequency generator write:
    def write(self, frequency=None, amplitude=None, wave=None):
        self.remote()
        
        #Set wave form
        if not wave == None and wave in ["SIN","TRI","SQR","ARB"]:
            self.query(wave)
        
        #Set frequency
        if not frequency == None:
            Cmd = "FRQ:{:.4f}".format(frequency)
            self.query(Cmd)
        
        #Set amplitude
        if not amplitude == None:
            Cmd = "AMP:{:.4f}".format(amplitude)
            self.query(Cmd)
            
        self.read()
        return self.frequency, self.amplitude



