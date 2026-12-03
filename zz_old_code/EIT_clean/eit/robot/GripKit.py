#This file creates a class to drive a GripKit gripper which is connected to a UR3 robtic arm
#Idea: upload small scripts to the robot, which make the gripper open and close.
#Problem: I can not get a direct feedback, whether a script is still in progress or was successfull
#Solution: Use of digital I/Os of robot to communicate between script on robot and this script
#Use 2 IO lines: before the script runs, set both to 0, at end of script the result is displayed by the lines:
# Bit    Bit   meaning
# fail   done
#  0     0    inital condition
#  0     1    for grip: success (holding part); for release: gripper is open
#  1     1    for grip: fail (not holding part)

#  1     0    forbidden/intermediate state (so software can check DONE-BIT for completeness of operation)

#Changelog:
#20181204:  - GripperID has to be set when instatiating the gripper
#           - removed unneccesary console output
#           - marked private functions wit a leading "_"

import time
from pathlib import Path

#define I/Os to use for communication
DONE_BIT = 7   #
FAIL_BIT = 6   #

#timeout for wait_for_completion
timeout = 10   #sec.

class Error(Exception):
  #Base class for exceptions in GripKit module
  pass

class ExecTimeoutError(Error):
    #Exception raised for timeouts

    def __init__(self):
        pass

class GripKit():
  def __init__(self, robot, GripperID):
    self.robot=robot           #the robot to which the gripper is connected to
    self.configure()
    self.GripperID = GripperID        #
    self.IsReferenced = False
    self.IsClosed = False
    self.IsOpen = False
    if not self.release() or not self.reference():
        raise RuntimeError("Gripper initialization failed")
    print ("## Gripper initialized")
  
  def configure(self, ReleaseLimit=50, NoPartLimit=0, SetForce=100):
    self.ReleaseLimit = ReleaseLimit
    self.NoPartLimit  = NoPartLimit
    self.SetForce     = SetForce

  def _reset_IO(self):
    self.robot.set_standard_digital_out(DONE_BIT, False)
    self.robot.set_standard_digital_out(FAIL_BIT, False)
    
    
  def _replace_all(self, text, dic):
      for i, j in dic.items():
          text = text.replace(i, j)
      return text
    
  def _send_script(self, file_to_send):
    dic = {"_GripperID":self.GripperID,  "_ReleaseLimit":"%.1f"%(self.ReleaseLimit), "_NoPartLimit":"%.1f"%(self.NoPartLimit), "_SetForce":"%i"%(self.SetForce), "\r":""}
    with (Path(__file__).parent / file_to_send).open("r") as f:
      script = f.read()
    script = self._replace_all(script, dic)
    
    for line in script.split("\n"):
      self.robot.send(line)

  def _wait_for_completion(self):
    later = time.time()+timeout
    retval = False
    while True:
      self.robot.sync()     # wait one update cycle of the robot
      if self.robot.robot_data["DigitalOutputBits"]["%i"%(DONE_BIT)] == True:
        retval = not self.robot.robot_data["DigitalOutputBits"]["%i"%(FAIL_BIT)]
        break
      
      elif time.time()>later:
        raise ExecTimeoutError()
    
    return retval
  
 
  def reference(self):
    #print("reference gripper", end="")
    self._reset_IO()
    self.IsReferenced = False
    self._send_script("./URCAP_Skripte/reference.script")
    ReturnValue = self._wait_for_completion()
    self.IsReferenced = ReturnValue
    return self.IsReferenced
    

  def grip(self):
    #print("close gripper")
    self._reset_IO()
    self.IsOpen = False
    self.IsClosed = False
    self._send_script("./URCAP_Skripte/grip.script")
    ReturnValue = self._wait_for_completion()
    if not ReturnValue:      # in case nothing has been gripped, open gripper
      self.release()
    
    self.IsClosed = ReturnValue
    if (self.IsClosed == False): # selbst ergänzt (VN)
        raise RuntimeError("Gripper failed to hold the object; sequence stopped.")
    self.IsOpen = not ReturnValue
    return self.IsClosed
    
  
  def release(self):
    #print("open gripper")
    self._reset_IO()
    self.IsOpen = False
    self.IsClosed = False
    self._send_script("./URCAP_Skripte/release.script")
    ReturnValue = self._wait_for_completion()
    self.IsOpen = ReturnValue
    self.IsClosed = not ReturnValue
    return self.IsOpen
