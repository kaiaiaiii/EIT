#This file creates a class to drive a UR3 robot arm

import socket
import struct
import threading
import time
import numpy as np

from scipy.spatial.transform import Rotation

class Error(Exception):
  #Base class for exceptions in UR3 module
  pass

class CommTimeoutError(Error):
  def __init__(self, message):
    super().__init__(message)
    self.message=message
    

class UR3():
    def __init__(self, HOST, PORT=30003, logfile = None):
        self.robot_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.robot_socket.settimeout(3)
        try:
          self.robot_socket.connect((HOST, PORT))
        except OSError:
          self.robot_socket.close()
          raise CommTimeoutError("Unable to open port to Host: %s, Port: %i"%(HOST, PORT))
        
        
        self.realtime = True
        self.tick = 1./125    #update rate for the realtime communications
        
        self.enable_pin = 2   # hard connected to Din0: Falling edge releases brakes and enables motors
        
        ## Data structure for robot status: This is the data returned by the robot
        ## Note: commented parts are not extracted from the data stream, maybe in the future
        self.robot_data={
                          "Timestamp":None,
                          "Robot Mode Data":{
                                            #"PhysicalRobotConnected":None, 
                                            #"RealRobotEnabled":None,
                                            #"RobotPowerOn":None,
                                            #"EmergencyStopped":None,
                                            #"ProtectiveStopped":None,
                                            #"ProgramRunning":None,
                                            #"ProgramPaused":None,
                                            #"RobotMode":None,
                                            #"ControlMode":None,
                                            #"TargetSpeedFraction":None,
                                            #"SpeedScaling":None,
                                            #"TargetSpeedFractionLimit":None
                                            },
                          "Joint Data":{
                                        "A":{"q_actual":None,"q_target":None,"qd_actual":None,"qd_target":None,"I_actual":None, "V_actual":None, "T_motor":None, "Joint_Mode":None},
                                        "B":{"q_actual":None,"q_target":None,"qd_actual":None,"qd_target":None,"I_actual":None, "V_actual":None, "T_motor":None, "Joint_Mode":None},
                                        "C":{"q_actual":None,"q_target":None,"qd_actual":None,"qd_target":None,"I_actual":None, "V_actual":None, "T_motor":None, "Joint_Mode":None},
                                        "D":{"q_actual":None,"q_target":None,"qd_actual":None,"qd_target":None,"I_actual":None, "V_actual":None, "T_motor":None, "Joint_Mode":None},
                                        "E":{"q_actual":None,"q_target":None,"qd_actual":None,"qd_target":None,"I_actual":None, "V_actual":None, "T_motor":None, "Joint_Mode":None},
                                        "F":{"q_actual":None,"q_target":None,"qd_actual":None,"qd_target":None,"I_actual":None, "V_actual":None, "T_motor":None, "Joint_Mode":None}
                                        },
                          "Tool Data":{},
                          "Masterboard Data":{},
                          "Cartesian Info":{
                                             "X":None,  "Y":None,  "Z":None,  "RX":None, "RY":None,  "RZ":None,
                                            "VX":None, "VY":None, "VZ":None, "VRX":None, "VRY":None, "VRZ":None
                                           },
                          "Kinematics Info":{},
                          "Configuration Data":{},
                          "Force Mode Data":{},
                          "Additional Info":{},
                          "Calibration Data":{},
                          "Safety Data":{},
                          "DigitalInputBits": {"0":0, "1":1, "2":2, "3":3, "4":4, "5":5, "6":6, "7":7},
                          "DigitalOutputBits":{"0":0, "1":1, "2":2, "3":3, "4":4, "5":5, "6":6, "7":7}
          }
        
        
        
            
        ## prepare the reception of data in the background, and wait until a packet arrived (this also enables a watchdog timer)
        self.logfile = logfile
        self.read_robot_data_thread = recv_bg(self.robot_socket, self.robot_data, logfile=self.logfile )
        self.sync()             #wait for a new packet of robot data to arrive
        
        ## Note: this is the target position as requested by the user. We will initialize it with the current position
        self.target_position = {
            "X": self.robot_data["Cartesian Info"]["X"],
            "Y": self.robot_data["Cartesian Info"]["Y"],
            "Z": self.robot_data["Cartesian Info"]["Z"],
            "RX":self.robot_data["Cartesian Info"]["RX"],
            "RY":self.robot_data["Cartesian Info"]["RY"],
            "RZ":self.robot_data["Cartesian Info"]["RZ"]
            }
        
        ## This is the via position as requested by the user. Only valid during "goto_via" movements, outdated otherwise. We will initialize it with the current position
        self.via = {
            "X": self.robot_data["Cartesian Info"]["X"],
            "Y": self.robot_data["Cartesian Info"]["Y"],
            "Z": self.robot_data["Cartesian Info"]["Z"]
            }
        
        self.linear_speed = .25  #m/s
        self.linear_accel = .1  #m/s**2
        
        self.joint_speed = 1  #rad/s
        self.joint_accel = 2  #rad/s**2
        
        self.accuracy = 0.0002 #m function "reach_target" returnes, if robot is closer than 
        
        self.joint_accuracy = 1e-3  #rad
        
        self.blend_radius = 0.
        self.via_accuracy = 0.001
        
        print ("## Robot initialized")
        
    def enable(self):
        self.set_standard_digital_out(self.enable_pin, True)
        self.sync()
        self.set_standard_digital_out(self.enable_pin, False)
        self.sync()
        
    def set_linear_speed(self, velocity):
        self.linear_speed = float(velocity)
        
    def set_linear_accel(self, accel):
        self.linear_accel = float(accel)
        
    def set_joint_speed(self, velocity):
        self.joint_speed = float(velocity)
        
    def set_joint_accel(self, accel):
        self.joint_accel = float(accel)
        
    def set_linear_accuracy(self, accuracy):
        accuracy = float(accuracy)
        if accuracy < 0.0001:
            accuracy = 0.0001
        self.accuracy = float(accuracy)
        
    def set_joint_accuracy(self, accuracy):
        accuracy = float(accuracy)
        if accuracy < 5e-4:         ##robot might not move at all if higher accuracy is set
            accuracy = 5e-4
        self.joint_accuracy = float(accuracy)
        
        
    def set_blend_radius(self, radius):
        self.blend_radius = float(radius)
        
    def set_via_accuracy(self, accuracy):
        accuracy = float(accuracy)
        if accuracy < 0.0001:         ##robot might not move at all if higher accuracy is set
            accuracy = 0.0001
        self.via_accuracy = float(accuracy)
    
    def send(self, command, out=False):
        if not command.endswith("\n"):
          command=command+"\n"
        if out:
            print (command, end="")
        self.robot_socket.sendall(command.encode())
    
    def send_script(self, file_to_send):
        with open(file_to_send, "r") as fi:
            for line in fi:
                line=line.replace("\r","")
                self.send(line)
            
    def goto(self, position, motion="linear", wait=True, rotationangle=None):
        #print ("Goto: ", position) #rotationangel should be given in degree
        #example for rotation arround the z axis: robot.goto([0.5,-0.005, 0.1,rx, ry, rz],rotationangle=90)
        self.target_position["X"] =position[0]
        self.target_position["Y"] =position[1]
        self.target_position["Z"] =position[2]
        self.target_position["RX"]=position[3]
        self.target_position["RY"]=position[4]
        self.target_position["RZ"]=position[5]
        if rotationangle!=None:
          rx0 = 0.0067
          ry0 = -3.141
          Thetta=rotationangle
          t=90-Thetta
          rxx=(t/360)*np.pi
          rx=rx0*np.cos(rxx)-ry0*np.sin(rxx)
          ry=(rx0*np.sin(rxx)+np.cos(rxx)*ry0)
          self.target_position["RX"]=np.abs(rx)
          self.target_position["RY"]=ry*(np.sign(rx))
        if motion=="linear":
          cmd = "movel"
          speed = self.linear_speed
          accel = self.linear_accel
        elif motion=="circular":
          cmd = "movej" #use joint mode, but provide a pose=> inverse kinemaics to determin joint position for movement
          speed = self.joint_speed
          accel = self.joint_accel
        else:
          raise ValueError("Unsupported motion: " + motion)
        blend = self.blend_radius
        send_string="%s(p[%.5f,%.5f,%.5f,%.5f,%.5f,%.5f], a=%.5f, v=%.5f, r=%.5f)"%(cmd,
             self.target_position["X"],  self.target_position["Y"],  self.target_position["Z"],
             self.target_position["RX"], self.target_position["RY"], self.target_position["RZ"],
             accel, speed, blend)
        self.send(send_string)
        if wait==True:
            self.reach_target()


    def goto_via(self, via, position, wait="target"):
        #print ("Goto: ", position)
        self.target_position["X"] =position[0]
        self.target_position["Y"] =position[1]
        self.target_position["Z"] =position[2]
        self.target_position["RX"]=position[3]
        self.target_position["RY"]=position[4]
        self.target_position["RZ"]=position[5]
        self.via["X"] = via[0]
        self.via["Y"] = via[1]
        self.via["Z"] = via[2]
        cmd = "movec"
        speed = self.linear_speed
        accel = self.linear_accel
        blend = self.blend_radius
        send_string="%s(p[%.5f,%.5f,%.5f,%.5f,%.5f,%.5f], p[%.5f,%.5f,%.5f,%.5f,%.5f,%.5f], a=%.5f, v=%.5f, r=%.5f)"%(cmd,
                  via[0],     via[1],       via[2], position[3], position[4], position[5],
             position[0], position[1], position[2], position[3], position[4], position[5],
             accel, speed, blend)
        self.send(send_string, out=True)
        if wait=="via":
            self.reach_via()
        if wait=="target" or wait==True:
            self.reach_target()


    def joint(self, joint_angles, wait=True):                  ## Winken in Grad, werden in rad umgerechnet
        grad_to_rad = 0.01745329
        self.target_position["A"] = joint_angles[0]*grad_to_rad
        self.target_position["B"] = joint_angles[1]*grad_to_rad
        self.target_position["C"] = joint_angles[2]*grad_to_rad
        self.target_position["D"] = joint_angles[3]*grad_to_rad
        self.target_position["E"] = joint_angles[4]*grad_to_rad
        self.target_position["F"] = joint_angles[5]*grad_to_rad
        send_string="movej([%.4f,%.4f,%.4f,%.4f,%.4f,%.4f], a=%.4f, v=%.4f)"%(
             self.target_position["A"],  self.target_position["B"],  self.target_position["C"],
             self.target_position["D"], self.target_position["E"], self.target_position["F"],
             self.joint_accel, self.joint_speed )
        self.send(send_string)
        if wait==True:
            self.joint_reach_target()
        
    def actual_position(self):
        return [self.robot_data["Cartesian Info"]["X"],  self.robot_data["Cartesian Info"]["Y"],  self.robot_data["Cartesian Info"]["Z"],
                self.robot_data["Cartesian Info"]["RX"], self.robot_data["Cartesian Info"]["RY"], self.robot_data["Cartesian Info"]["RZ"]]
    
    def dist_to_target(self):
        dist_x = self.robot_data["Cartesian Info"]["X"]-self.target_position["X"]
        dist_y = self.robot_data["Cartesian Info"]["Y"]-self.target_position["Y"]
        dist_z = self.robot_data["Cartesian Info"]["Z"]-self.target_position["Z"]
        return (dist_x**2+dist_y**2+dist_z**2)**0.5
    
    def dist_to_via(self):
        dist_x = self.robot_data["Cartesian Info"]["X"]-self.via["X"]
        dist_y = self.robot_data["Cartesian Info"]["Y"]-self.via["Y"]
        dist_z = self.robot_data["Cartesian Info"]["Z"]-self.via["Z"]
        return (dist_x**2+dist_y**2+dist_z**2)**0.5

    def joint_dist_to_target(self):
        acc = 0.
        for i,char in enumerate(("A","B","C","D","E","F")):      #iterate over every joint
            acc+= (self.robot_data["Joint Data"][char]["q_actual"]-self.target_position[char])**2
        return (acc)**.5

    def orientation_error(self):
        actual = [self.robot_data["Cartesian Info"][k] for k in ("RX", "RY", "RZ")]
        target = [self.target_position[k] for k in ("RX", "RY", "RZ")]
        return (Rotation.from_rotvec(actual).inv() * Rotation.from_rotvec(target)).magnitude()

    def close(self):
        receiver = getattr(self, "read_robot_data_thread", None)
        if receiver is not None:
            receiver.close()
        else:
            self.robot_socket.close()

    def reach_target(self):
        deadline = time.monotonic() + 60
        while self.dist_to_target() > self.accuracy+self.blend_radius or self.orientation_error() > 0.01:
            if time.monotonic() > deadline:
                raise TimeoutError("Robot did not reach target within 60 s")   #allow for 0.1mm deviation
            #print (self.dist_to_target(), self.accuracy )
            self.sleep_tick()
            
    def reach_via(self):
        deadline = time.monotonic() + 60
        while self.dist_to_via() > self.via_accuracy+self.blend_radius:
            if time.monotonic() > deadline:
                raise TimeoutError("Robot motion timed out")   #allow for 0.1mm deviation
            print (self.dist_to_via(), self.via_accuracy, self.blend_radius )
            self.sleep_tick()
            
    def joint_reach_target(self):
        deadline = time.monotonic() + 60
        while self.joint_dist_to_target() > self.joint_accuracy:
            if time.monotonic() > deadline:
                raise TimeoutError("Robot motion timed out")   #allow for 0.1mm deviation
            #print (self.joint_dist_to_target(), self.joint_accuracy)
            self.sleep_tick()
            

    def at_target(self):
        return self.dist_to_target() <= self.accuracy
    
    def joint_at_target(self):
        return self.joint_dist_to_target() <= self.joint_accuracy
    
    def popup(self, message):
        send_string = "popup(\""+message+"\")"
        self.send(send_string)
        
    def set_tool_digital_out(self, tool, state):
        if tool in [0,1]:
            state = bool(state)
            send_string = "set_tool_digital_out(%i,%s)"%(tool, state)
            self.send(send_string)
            self.sync()
        else:
            print ("tool not element of [0,1]")
        
    def set_standard_digital_out(self, pin, state):
        if pin in range(8):
            state = bool(state)
            send_string = "set_standard_digital_out(%i,%s)"%(pin, state)
            self.send(send_string)
            deadline = time.monotonic() + 10
            while (self.robot_data["DigitalOutputBits"]["%i"%(pin)] != state):
              if time.monotonic() > deadline:
                raise TimeoutError("Robot digital output acknowledgement timed out")
              self.sync()
        
    #def set_configurable_digital_out(self, pin, state):
        #if pin in range(8):
            #state = bool(state)
            #send_string = "set_configurable_digital_out(%i,%s)"%(pin, state)
            #self.send(send_string)
            #while (self.robot_data["DigitalOutputBits"]["%i"%(pin)] != state):
              #self.sync()
        #else:
            #print ("pin %i not element of [0,7]"%(pin))

    def set_variable(self, variable, value):
        send_string = "%s=%s"%(variable, value)
        self.send(send_string)

    def sleep_tick(self):
        self.sync()
        #time.sleep(self.tick)

    def sync(self):             #wait for a new packet of robot data to arrive
        try:
          self.read_robot_data_thread.wait_for_data()
        except:
          print ("Connection to robot lost, can not continue")
          raise

###################################################################################################
# receive the data send by the robot in background
#logfile="UR3_movements.log"

class recv_bg:
    """Receive complete 1108-byte realtime packets, including fragmented TCP reads."""
    def __init__(self, robot_socket, robot_data, logfile=None):
        self.robot_socket = robot_socket
        self.robot_data = robot_data
        self.logfile = logfile
        self.condition = threading.Condition()
        self.sequence = 0
        self.failure = None
        self.stopped = False
        self.current_data = False
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def _read_exact(self, count):
        data = bytearray()
        while len(data) < count:
            chunk = self.robot_socket.recv(count-len(data))
            if not chunk:
                raise ConnectionError("Robot closed the TCP connection")
            data.extend(chunk)
        return bytes(data)

    def my_read(self):
        size = int.from_bytes(self._read_exact(4), 'big')
        if size != 1108:
            raise ValueError(f"Unsupported UR realtime packet size {size}; expected 1108")
        return self._read_exact(size-4)

    def run(self):
        try:
            while not self.stopped:
                data = self.my_read()
                with self.condition:
                    self.decode_state(data)
                    self.sequence += 1
                    self.condition.notify_all()
        except Exception as exc:
            with self.condition:
                self.failure = exc
                self.condition.notify_all()

    def wait_for_data(self):
        with self.condition:
            seq = self.sequence
            ok = self.condition.wait_for(lambda: self.sequence != seq or self.failure is not None, timeout=3)
            if not ok or self.failure is not None:
                raise CommTimeoutError(f"Robot communication failed: {self.failure}")

    def close(self):
        self.stopped = True
        try:
            self.robot_socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.robot_socket.close()
        self.thread.join(timeout=4)

    def decode_state(self, data):  #decoding the realtime data!
        if not len(data) == 8*138:
            #print ("Received data set of length %i in realtime mode. Expected %i. Skipping..."%(len(data), 8*138))
            pass
            
        else:
            #realtime_data = struct.unpack(">"+"d"*138, data[:])
            realtime_data = struct.unpack(">"+"d"*85+"Q"+"d"*44+"Q"+"d"*7, data[:])
            self.robot_data["Timestamp"] = realtime_data[0]
            
            for i,char in enumerate(("A","B","C","D","E","F")):      #iterate over every joint
                    self.robot_data["Joint Data"][char]["q_actual"]  =realtime_data[31+i]
                    self.robot_data["Joint Data"][char]["q_target"]  =realtime_data[1+i]
                    self.robot_data["Joint Data"][char]["qd_actual"] =realtime_data[37+i]
                    self.robot_data["Joint Data"][char]["qd_target"] =realtime_data[7+i]
                    self.robot_data["Joint Data"][char]["I_actual"]  =realtime_data[43+i]
                    self.robot_data["Joint Data"][char]["V_actual"]  =realtime_data[125+i]
                    self.robot_data["Joint Data"][char]["T_motor"]   =realtime_data[86+i]
                    self.robot_data["Joint Data"][char]["Joint_Mode"]=realtime_data[96+i] #I highly doubt this is correct. Check!
            
            self.robot_data["Cartesian Info"]["X"]  = realtime_data[55]
            self.robot_data["Cartesian Info"]["Y"]  = realtime_data[56]
            self.robot_data["Cartesian Info"]["Z"]  = realtime_data[57]
            self.robot_data["Cartesian Info"]["RX"] = realtime_data[58]
            self.robot_data["Cartesian Info"]["RY"] = realtime_data[59]
            self.robot_data["Cartesian Info"]["RZ"] = realtime_data[60]
            
            self.robot_data["Cartesian Info"]["VX"]  = realtime_data[61]
            self.robot_data["Cartesian Info"]["VY"]  = realtime_data[62]
            self.robot_data["Cartesian Info"]["VZ"]  = realtime_data[63]
            self.robot_data["Cartesian Info"]["VRX"] = realtime_data[64]
            self.robot_data["Cartesian Info"]["VRY"] = realtime_data[65]
            self.robot_data["Cartesian Info"]["VRZ"] = realtime_data[66]
            
            for i in range(8):
              self.robot_data["DigitalInputBits"][str(i)] = bool(realtime_data[85] & 1<<i)
            
            # this is a wired way how UR encodes 8 bits, it appears to be a floating point format,
            # encoding the decimal representation of the binary data. Now I have to decode them. Sorry for the mess
            HBS = ((realtime_data[130]>>6*8+4) +1) & 7 #highest bit which is set
            BP  = realtime_data[130]>>5*8+4 & 255 #Bit pattern below HRS (excluding the highest bit - which is 1 by default - see e.g. float16)
            BIN = ((BP|256) << HBS) * (realtime_data[130]!=0) # set implicit bit, bit shift and special handling for the zero
            BIN = BIN >> 8
            #print (bin(BIN))
            for i in range(8):
              self.robot_data["DigitalOutputBits"][str(i)] = bool(BIN & 1<<i)
            
            self.current_data = True
