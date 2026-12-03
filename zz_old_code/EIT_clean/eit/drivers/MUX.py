#! /usr/bin/env python3

# Installation von pyserial:
# conda install pyserial

# changelog:
# 06.04.22  "clear" now just clears the buffer
#           "reset" clears buffer and updates
#
#


import serial
import serial.tools.list_ports
import time

class switch:
    def __init__(self, comport=None, verbose=True):
        #self.dev = serial.Serial(port, 115200, timeout = 0.05)
        #self.verbose = verbose
        #time.sleep(2)
        #self.dev.readlines()

        
        self.port = comport
        self.verbose = verbose
        self.ID = "None"
        self.dev = None
        
        available_ports = serial.tools.list_ports.comports()
        if comport == None:
            comports = [comport.device for comport in available_ports if comport.manufacturer == "FTDI"]
        else:
            comports = [comport] # convert to list with one entry (for iteration)
        
        if self.verbose:
            print ("Available ports: {:}".format(comports))
            
        for port in comports:
            # try to open each port. if successful: try to read ID
            if verbose:
                print ("Testing: {}".format(port))
            
            try:
                self.dev = serial.Serial(port, 115200, timeout=2)
                time.sleep(2.5)     # wait until port is ready
                
            except:
                if verbose:
                    print ("Problem opening {:s}".format(port))
                self.dev = None
                continue
            
            self.dev.reset_input_buffer()
            self.ping()
            
            if verbose:
                print (self.ID)
            
            if self.ID[:3] == "EIT":
                self.port = port
                break
            else:
                self.dev.close()
                self.dev = None
        
        # finally: Return success or not
        if not self.dev == None:
            print ("MUX found: {:s}".format(self.port))
        else:
            raise ConnectionError("MUX not found; set an explicit serial port.")
            #     
        
        self.clear()
    
    
    
    def query(self, command, verbose=True):
        if self.verbose:
            print("<< {:s}".format(command))
        self.dev.write((command+"\r").encode())
        answer = self.dev.readline().decode().strip()
        if not answer or "error" in answer.lower():
            raise IOError(f"MUX command {command!r} failed: {answer!r}")
        if self.verbose:
            print (">> {:s}".format(answer))
        return answer
    
    def ping(self):
        self.ID = self.query("ping")
        return self.ID
        
    def reset(self):
        self.clear()
        return self.update()  # also compatible with the archived v2 firmware
    
    def clear(self):
        return self.query("clear")
    
    def update(self):
        return self.query("update")
    
    def select(self, channel, pin):
        if not 0 <= channel < 4 or not 0 <= pin < 32:
            raise ValueError("MUX channel must be 0..3 and pin 0..31")
        return self.query("set {:02d} {:02d}".format(channel,pin))

    def close(self):
        if self.dev is not None:
            try:
                self.reset()
            finally:
                self.dev.close()
                self.dev = None
    
        
