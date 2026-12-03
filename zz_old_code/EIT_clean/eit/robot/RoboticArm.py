
from . import UR3 #Roboter
from . import GripKit #Greifer
import matplotlib.pyplot as plt

# Explicit connection: importing this module never contacts the robot.
robot = None
gripper = None

def connect(host, gripper_id="CRG 30-050 SN:000316"):
    global robot, gripper
    if robot is not None:
        raise RuntimeError("Robot is already connected")
    robot = UR3.UR3(host)
    try:
        robot.set_linear_speed(0.2)
        robot.set_linear_accel(0.05)
        gripper = GripKit.GripKit(robot, GripperID=gripper_id)
        gripper.configure(ReleaseLimit=30, NoPartLimit=20., SetForce=50)
    except BaseException:
        close()
        raise

def close():
    global robot, gripper
    if robot is not None:
        robot.close()
    robot = None
    gripper = None

# Grundorientierung
rx = 0.0067
ry = -3.141
rz = 0.0107

#%%
rx = 0.0067
ry = -3.141
rz = 0.0107
def orient_home():
    robot.joint([180,-90,90,-90,-90,90])      ## Ellenbogen 90, Hand2 90 #225
def go_home():
    #zurück in home position
    print("Fahre in Ausgangsposition")
    robot.goto([0.5, 0, 0.2,rx, ry, rz])
def kreis_holen(Phantom):
    print("Phantom wird geholt")
    #zu Teilposition fahren
    robot.goto([Phantom.homeposition[0], Phantom.homeposition[1],0.15,rx, ry, rz])
    #runterfahren zum Phantom
    robot.goto([Phantom.homeposition[0], Phantom.homeposition[1], Phantom.homeposition[2],rx,ry, rz])
    #greifen an markierter Position
    gripper.grip()
    #zu Teilposition fahren
    robot.goto([Phantom.homeposition[0], Phantom.homeposition[1],0.15,rx, ry, rz])
    #zurück in home position
    go_home() 
def kreis_SchaleAbsetzen(Phantom,Shell, Z = 0.0444, rx = 0.0067, ry = -3.141, rz = 0.0128):
    
    robot.goto([Phantom.position[0],Phantom.position[1], 0.15,Phantom.rotation_Roboter[0], Phantom.rotation_Roboter[1], rz])
    print("Phantom wird in der Schale abgelegt")
    #verschieben
    robot.goto([Phantom.position[0],Phantom.position[1], Shell.Centerpoint[2], Phantom.rotation_Roboter[0], Phantom.rotation_Roboter[1], rz])
    #runterfahren
    robot.goto([Phantom.position[0],Phantom.position[1], Shell.Centerpoint[2]-0.0005, Phantom.rotation_Roboter[0], Phantom.rotation_Roboter[1], rz])
    #hochfahren
    robot.goto([Phantom.position[0],Phantom.position[1], Shell.Centerpoint[2]+0.015, Phantom.rotation_Roboter[0], Phantom.rotation_Roboter[1], rz])
    ##runterfahren -0.001 ist um beim absetzen etwas fester zu drücken und somit das wegrutschen zu verhindern
    robot.goto([Phantom.position[0],Phantom.position[1], Shell.Centerpoint[2]-0.001, Phantom.rotation_Roboter[0], Phantom.rotation_Roboter[1], rz])
    #loslassen
    gripper.release()
    #etwas hochfahren
    robot.goto([Phantom.position[0],Phantom.position[1], 0.15, Phantom.rotation_Roboter[0], Phantom.rotation_Roboter[1], rz])
    #zurück in home position
    go_home()
def kreis_SchaleEntnehmen(Phantom,Shell, Z = 0.0444, rx = 0.0067, ry = -3.141, rz = 0.0128):
    print("Phantom wird aus der Schale genommen")
    #zu neuer Teilposition fahren
    robot.goto([Phantom.position[0],Phantom.position[1], 0.15, Phantom.rotation_Roboter[0], Phantom.rotation_Roboter[1], rz])
    #runterfahren +0.0002 ist um das phanthom bisschen höher zu greifen und beim absetzen etwas fester zu drücken und somit das wegrutschen zu verhindern
    robot.goto([Phantom.position[0],Phantom.position[1], Shell.Centerpoint[2], Phantom.rotation_Roboter[0], Phantom.rotation_Roboter[1], rz])
    #greifen an Position2
    gripper.grip()
    #hochfahren
    robot.goto([Phantom.position[0],Phantom.position[1], 0.15, Phantom.rotation_Roboter[0], Phantom.rotation_Roboter[1], rz])
    go_home()
def kreis_go_home(Phantom):
    print("Phantom wird zurückgebracht")
    #zurück nach oben
    robot.goto([0.5, 0, 0.2,rx, ry, rz])
    #zurückfahren zu markierter Position
    robot.goto([Phantom.homeposition[0], Phantom.homeposition[1], 0.15, rx, ry, rz])
    #runterfahren
    robot.goto([Phantom.homeposition[0], Phantom.homeposition[1], Phantom.homeposition[2], rx, ry, rz])
    #loslassen
    gripper.release()
    #hochfahren
    robot.goto([Phantom.homeposition[0], Phantom.homeposition[1], 0.15, rx, ry, rz])
    #zurück in home position
    go_home()
def OrientShell(Phantom,Shell): #muss noch an den Mittelpunkt angepasst werden
    xm=Shell.Centerpoint[0]
    ym=Shell.Centerpoint[1]
    #damit das Phantom nicht platziert wird, sondern oberhalb der schale sich bewegt
    y_l=Shell.AllowedMovingRange-Phantom.a
    x_l=Shell.AllowedMovingRange-Phantom.b
    #mitte
    robot.goto([xm,ym, 0.15,rx, ry, rz])
    robot.goto([xm,ym, Shell.Centerpoint[2]+0.05,rx, ry, rz])
    input("Press any Key to proceed")
    #oben
    robot.goto([xm, ym+y_l, Shell.Centerpoint[2]+0.05,rx, ry, rz])
    input("Press any Key to proceed")
    #unten
    robot.goto([xm, ym-y_l, Shell.Centerpoint[2]+0.05,rx, ry, rz])
    input("Press any Key to proceed")
    #rechts
    robot.goto([xm+x_l, ym, Shell.Centerpoint[2]+0.05,rx, ry, rz])
    input("Press any Key to proceed")
    #links
    robot.goto([xm-x_l,ym, Shell.Centerpoint[2]+0.05,rx, ry, rz])
    answer=input("Is this the Center? Please return 'Yes', if it is the Center or press Enter to Adjust the Centerpoint \n")
    if answer=="yes" or answer=="Yes":
        #mitte
        Phantom.position=[xm,ym]
        kreis_SchaleAbsetzen(Phantom,Shell) #0.5 und 0.035= oberer Rand// 0.5 und -0,035= unterer Rand
        kreis_SchaleEntnehmen(Phantom,Shell)#0.465 und 0 = linker rand und 0.535 und 0= rechter Rand
        #oben
        Phantom.position=[xm, ym+y_l]
        kreis_SchaleAbsetzen(Phantom,Shell) #0.5 und 0.035= oberer Rand// 0.5 und -0,035= unterer Rand
        kreis_SchaleEntnehmen(Phantom,Shell)#0.465 und 0 = linker rand und 0.535 und 0= rechter Rand
        #unten
        Phantom.position=[xm, ym-y_l]
        kreis_SchaleAbsetzen(Phantom,Shell) #0.5 und 0.035= oberer Rand// 0.5 und -0,035= unterer Rand
        kreis_SchaleEntnehmen(Phantom,Shell)#0.465 und 0 = linker rand und 0.535 und 0= rechter Rand
        #rechts
        Phantom.position=[xm+x_l, ym]
        kreis_SchaleAbsetzen(Phantom,Shell) #0.5 und 0.035= oberer Rand// 0.5 und -0,035= unterer Rand
        kreis_SchaleEntnehmen(Phantom,Shell)#0.465 und 0 = linker rand und 0.535 und 0= rechter Rand
        #links
        Phantom.position=[xm-x_l, ym]
        kreis_SchaleAbsetzen(Phantom,Shell) #0.5 und 0.035= oberer Rand// 0.5 und -0,035= unterer Rand
        kreis_SchaleEntnehmen(Phantom,Shell)#0.465 und 0 = linker rand und 0.535 und 0= rechter Rand
def GetAndPlacePhantoms(Phantoms,Shell):
    a=len(Phantoms) 
    for i in range (0,a):
        kreis_holen(Phantoms[i])
        kreis_SchaleAbsetzen(Phantoms[i],Shell)
def PreparePhantomsForNextPlacement(Phantoms,Shell):
    #alle phantome bis auf das erste phantom, werden zurückgebracht und das erste Phantom wird gegriffen
    a=len(Phantoms) 
    for i in range (1,a):
        kreis_SchaleEntnehmen(Phantoms[i],Shell)
        kreis_go_home(Phantoms[i])
    kreis_SchaleEntnehmen(Phantoms[0],Shell)
def ChangePositionPhantoms(Phantoms,Shell):
    #zunächst wird die position von dem bereits gegriffenen phantom in der schale geändert
    kreis_SchaleAbsetzen(Phantoms[0],Shell)
    #dann werden alle anderen phantome reingestellt
    a=len(Phantoms) 
    for i in range (1,a):
        kreis_holen(Phantoms[i])
        kreis_SchaleAbsetzen(Phantoms[i],Shell)
def ReturnPhantoms(Phantoms,Shell):
    a=len(Phantoms) 
    for i in range (0,a):
        kreis_SchaleEntnehmen(Phantoms[i],Shell)
        kreis_go_home(Phantoms[i])
def GetNewPositions(Phantoms,Shell):
    a=len(Phantoms) 
    for i in range (0,a):
        if i==0:
           Phantoms[i].GetNewPositionPhantom(Shell)
        else:
           Phantoms[i].GetNewPositionPhantom(Shell,Phantoms[i-1].CurrentImage)
def GetPlots(Phantoms,Shell):
    a=len(Phantoms) 
    for i in range (0,a):
        if i==0:
           Phantoms[i].GetNewPlotPhantom(Shell)
        else:
           Phantoms[i].GetNewPlotPhantom(Shell,Phantoms[i-1].plot)
