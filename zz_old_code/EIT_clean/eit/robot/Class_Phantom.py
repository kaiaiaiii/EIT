#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 13 13:31:42 2022

@author: deniz
"""
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as Patch
import math

#Unit is in m
class Shell():
    
    
    
    def __init__(self,InnerDiameter,Centerpoint):
        self.InnerDiameter=InnerDiameter
        #Centerpoint =[x,y,z]
        self.Centerpoint=Centerpoint
        #Calculation of the allowed moving Range with a safezone of 4mm
        self.AllowedMovingRange=(self.InnerDiameter/2)-0.006
    def __PlotInShell__(self,Phantom,PhantomPlot):
        #here should the plot happend and be returned
        #variables
        PhantomPlot=PhantomPlot
        #angle
        drehwinkel=90-Phantom.Drehwinkel
        print(Phantom.ClassName,Phantom.Drehwinkel)
        Th=np.deg2rad(drehwinkel)
        #Koordinaten des Mittelpunkts x+y (z verändert sich normalerweise nie)
        xm=self.Centerpoint[0]
        ym=self.Centerpoint[1]
        x_rob=Phantom.position[0]
        y_rob=Phantom.position[1]
        r_inner=self.InnerDiameter/2
        r=self.AllowedMovingRange
        #Plotting rotated Ellipse
        xlin = np.linspace(xm-2*r, xm+2*r, 1000)
        ylin = np.linspace(ym-1.4*r, ym+1.4*r, 1000)
        X, Y = np.meshgrid(xlin,ylin)
        #helper function that will create the different patches
        def GetPatchEllipsis(a,b,x0,y0):
            PatchEllipsis=Patch.Ellipse((x0,y0),2*b,2*a, angle=drehwinkel)
            return PatchEllipsis
        def GetPatchTriangle(a,x0,y0):
            #The startposition of the triangle has to be rotated by 90°
            Th_tri=Th
            side_length = a
            #Calculate the x and y coordinates of each corner
            x1 = x0 + (side_length / 2)
            y1 = y0 - (side_length / (math.sqrt(3)*2))
            
            x2 = x0 - (side_length / 2)
            y2 = y0 - (side_length / (math.sqrt(3)*2))

            x3 = x0
            y3 = y0 + (side_length / math.sqrt(3))
            #rotate the points arround the center
            x1_rot=(x1-x0)*math.cos(Th_tri)-(y1-y0)*math.sin(Th_tri)+x0
            y1_rot=(x1-x0)*math.sin(Th_tri)+(y1-y0)*math.cos(Th_tri)+y0
            
            x2_rot=(x2-x0)*math.cos(Th_tri)-(y2-y0)*math.sin(Th_tri)+x0
            y2_rot=(x2-x0)*math.sin(Th_tri)+(y2-y0)*math.cos(Th_tri)+y0
            
            x3_rot=(x3-x0)*math.cos(Th_tri)-(y3-y0)*math.sin(Th_tri)+x0
            y3_rot=(x3-x0)*math.sin(Th_tri)+(y3-y0)*math.cos(Th_tri)+y0
            #Create a list of the triangles corners
            Corners_Triangle = [(x1_rot,y1_rot),(x2_rot,y2_rot),(x3_rot,y3_rot)]
            #Create Patch for Triangle
            Patch_Triangle=Patch.Polygon(Corners_Triangle)
            return Patch_Triangle    
        def GetPatchRectangle(a,b,x0,y0):
            #The rectangle is drawn from the bottom left corner
            #get bottom left corner
            xl=x0-(b/2)
            yl=y0-(a/2)
            #rotate arround the centerpoint
            xl_rot=(xl-x0)*math.cos(Th)-(yl-y0)*math.sin(Th)+x0
            yl_rot=(xl-x0)*math.sin(Th)+(yl-y0)*math.cos(Th)+y0
            #rotate with angle
            PatchRectangle=Patch.Rectangle((xl_rot,yl_rot),b,a, angle=drehwinkel)
            return PatchRectangle
        #_______________________________________________________________________________
        if PhantomPlot==None:
            plt.clf()
            newfig=plt.figure()
            axis = newfig.add_subplot(111)
            Dish=GetPatchEllipsis(r_inner,r_inner,xm, ym)
            Dish.fill=False
            axis.add_patch(Dish)
            MovingRange=GetPatchEllipsis(r,r,xm, ym)
            MovingRange.fill=False
            axis.add_patch(MovingRange)
            if (Phantom.ClassName=="Ellipsis"):
                #variables:
                #short side of the ellipsis in mm
                a=Phantom.a
                #long side of the ellipsis in mm
                b=Phantom.b
                Ellips=GetPatchEllipsis(a,b,x_rob, y_rob)
                Ellips.fill=False
                axis.add_patch(Ellips)
            elif (Phantom.ClassName=="Triangle"):
                #variables:
                #sidelength of the triangle in mm 
                a=Phantom.a
                Triangle=GetPatchTriangle(a,x_rob, y_rob)
                Triangle.fill=False
                axis.add_patch(Triangle)
            elif (Phantom.ClassName=="Rectangle"):
                #variables:
                #short side of the ellipsis in mm
                a=Phantom.a
                #long side of the ellipsis in mm
                b=Phantom.b
                Rect=GetPatchRectangle(a,b,x_rob, y_rob)
                Rect.fill=False
                axis.add_patch(Rect)
            axis.set_xlim(xm-2*r, xm+2*r)
            axis.set_ylim(ym-1.4*r, ym+1.4*r)
            plt.xlabel("X_rob-axis", fontsize = 15) 
            plt.ylabel("Y_rob-axis",fontsize = 15)
            return newfig
        else :
            newfig=PhantomPlot
            axis=newfig.axes[0]
            if (Phantom.ClassName=="Ellipsis"):
                #variables:
                #short side of the ellipsis in mm
                a=Phantom.a
                #long side of the ellipsis in mm
                b=Phantom.b
                Ellips=GetPatchEllipsis(a,b,x_rob, y_rob)
                Ellips.fill=False
                axis.add_patch(Ellips)
            elif (Phantom.ClassName=="Triangle"):
                #variables:
                #sidelength of the triangle in mm 
                a=Phantom.a
                Triangle=GetPatchTriangle(a,x_rob, y_rob)
                Triangle.fill=False
                axis.add_patch(Triangle)
            elif (Phantom.ClassName=="Rectangle"):
                #variables:
                #short side of the ellipsis in mm
                a=Phantom.a
                #long side of the ellipsis in mm
                b=Phantom.b
                Rect=GetPatchRectangle(a,b,x_rob, y_rob)
                Rect.fill=False
                axis.add_patch(Rect)
            return newfig
   #______________________________________________________________ 
        
    def __GetPossibleCenterpoint__(self,Phantom, dtype = "uint8"):
        #here the erodefunction will be performed and will return a random Centerpoint
        #variables
        CurrentImage=Phantom.CurrentImage
        #maximum and minimum length of the gripper from the robotic arm(the gripper is seen as a rectangle, when the gripper is open)
        max_length=355
        min_length=100
        #distance_between_objects in mm
        #+0.002m so the phantoms doesnt touch each other
        dis_bet_obj=0.004
        #thickness that needs to be added in pixel_coordinates
        s=int((dis_bet_obj/2)*10000)
        #radius of the shell in pixel_coordinates
        r=(int)(self.AllowedMovingRange*10000)
        #image size
        img_size=int(r*2)+1
        #coordinates of the centerpoint
        xm=self.Centerpoint[0]
        ym=self.Centerpoint[1]
        #calculate the angle to be used in the erode function
        drehwinkel=Phantom.Drehwinkel
        #Helper functions 
        #to draw the different shapes:
        def RotatedEllipsis(a,b,x0,y0):
            # create image
            Phantom = np.zeros((img_size,img_size,1), dtype = "uint8")
            #calculate needed angle:
            rx1=np.deg2rad(drehwinkel)
            #new Th, this calculation is important to get the startposition right 
            Th=np.pi-rx1
            #drawing in the ellipsis
            cv2.ellipse(Phantom,(x0,y0),(a,b),np.rad2deg(Th),0,360,(255),-1)
            return Phantom
        def RotatedTriangle(a,x0,y0):
            # create image
            Phantom = np.zeros((img_size,img_size,1), dtype = "uint8")
            # Define the center point and side length of the triangle
            side_length = a

            # Calculate the x and y coordinates of each corner
            x1 = x0 + (side_length / 2)
            y1 = y0 - (side_length / (math.sqrt(3)*2))

            x2 = x0 - (side_length / 2)
            y2 = y0 - (side_length / (math.sqrt(3)*2))

            x3 = x0
            y3 = y0 + (side_length / math.sqrt(3))
            #Create a list of the triangle's corners
            corners = np.array([[(x1, y1), (x2, y2), (x3, y3)]], np.int32)
            #Draw the triangle on the image
            cv2.fillPoly(Phantom, corners,(255))
            #Get the rotation matrix
            rotation_matrix = cv2.getRotationMatrix2D((x0, y0), drehwinkel-90, 1)
            #Rotate the image
            Phantom = cv2.warpAffine(Phantom, rotation_matrix, (Phantom.shape[1], Phantom.shape[0]))
            #drawing the rectangle for the gripper
            return Phantom
        def RotatedRectangle(a,b,x0,y0):
            # create image
            Phantom = np.zeros((img_size,img_size,1), dtype = "uint8")
            #drawing the rectangle 
            rot_rectangle=((x0,y0),(b,a),90-(drehwinkel))
            box = cv2.boxPoints(rot_rectangle) 
            #Convert into integer values
            box = box.astype(np.intp)
            cv2.drawContours(Phantom,[box],0,(255),-1)
            return Phantom
        #to randomize the position
        def GenerateRandomPosition(img_erosion,r,xm,ym):
            lösung=np.argwhere(img_erosion == 255)
            if not len(lösung):
                raise ValueError("No admissible phantom position remains")
            #zufällige zahl generieren
            randomnumber=np.random.randint(0,int(len(lösung)))
            x_pix=int(lösung[randomnumber][1])
            y_pix=int(lösung[randomnumber][0])
            #umrechnen in ursprungs koordinaten
            x_origin=((lösung[randomnumber][1]-(r))/(10000))
            y_origin=((lösung[randomnumber][0]-(r))/(10000))
            #umrechnen von den ursprungskoordinaten zu den roboter koordinaten
            x_rob=x_origin+xm
            y_rob=y_origin+ym
            #print new position
            print("x_origin= ",x_origin,"y_origin= ",y_origin,"x_rob= ",x_rob,"y_rob= ",y_rob,"rotation=",drehwinkel)
            return x_pix,y_pix,x_rob,y_rob
        def SetCurrentImage(Dish,Phantom,Erosion,CurrentImage):
            #image = cv2.resize(Dish, (720, 720))
            #image = cv2.resize(Phantom, (720, 720))
            #image = cv2.resize(Erosion, (720, 720))
            #image = cv2.resize(CurrentImage, (720, 720))
            #cv2.imshow("Dish.jpg",Dish);
            #cv2.imshow("Phantom.jpg",Phantom);
            #cv2.imshow("Erosion.jpg",Erosion)
            #cv2.imshow("CurrentImage.jpg",CurrentImage)
            #cv2.waitKey(0)
            #cv2.destroyAllWindows();
            #cv2.imwrite("Spielzeug.jpg",cv2.flip(CurrentImage,0))
            return CurrentImage
       
        #_______________________________________________________________________________
        if (Phantom.ClassName=="Ellipsis"):
            #variables:
            #short side of the ellipsis in mm transformed into Pixel (multiplied with 10000)
            a=int(Phantom.a*10000)
            #long side of the ellipsis in mm transformed into Pixel (multiplied with 10000)
            b=int(Phantom.b*10000)
            if CurrentImage.size!=0:
                Dish = CurrentImage
                Phantom = RotatedEllipsis(a+s,b+s,r,r)
                #drawing in the rectangle for the gripper
                Mask=RotatedRectangle(max_length,min_length,r,r)
                Phantom=cv2.bitwise_or(Phantom,Mask)
                Erosion=cv2.erode(Dish, Phantom)
                #drawing new image
                x_pix,y_pix,x_rob,y_rob=GenerateRandomPosition(Erosion,r,xm,ym)
                Phantom_Mask=RotatedEllipsis(a, b, x_pix, y_pix)
                CurrentImage=cv2.bitwise_xor(Dish,Phantom_Mask)
                CurrentImage=SetCurrentImage(Dish, Phantom, Erosion, CurrentImage)
                return x_rob,y_rob,CurrentImage
            else :
                Dish = np.zeros((img_size,img_size,1), dtype = "uint8") 
                cv2.circle(Dish, (r,r), (r),(255),-1)
                #exclude the center by a circle with a radius of 4mm
                cv2.circle(Dish,(r,r),((int)(0.004*10000)),(0),-1)
                Phantom = RotatedEllipsis(a,b,r,r)
                Erosion=cv2.erode(Dish, Phantom)
                #drawing new image
                x_pix,y_pix,x_rob,y_rob=GenerateRandomPosition(Erosion,r,xm,ym)
                Phantom_Mask=RotatedEllipsis(a, b, x_pix, y_pix)
                CurrentImage=cv2.bitwise_xor(Dish,Phantom_Mask)
                CurrentImage=SetCurrentImage(Dish, Phantom, Erosion, CurrentImage)
                return x_rob,y_rob,CurrentImage
        #_______________________________________________________________________________
        elif(Phantom.ClassName=="Triangle"):
            #variables:
            #sidelength of the triangle in mm transformed into Pixel (multiplied with 10000)
            a=int(Phantom.a*10000)
            if CurrentImage.size!=0:
                Dish = CurrentImage
                #drawing the triangle
                Phantom=RotatedTriangle(a+s, r, r)
                #drawing in the rectangle for the gripper
                Mask=RotatedRectangle(max_length,min_length,r,r)
                Phantom=cv2.bitwise_or(Phantom,Mask)
                Erosion=cv2.erode(Dish, Phantom)
                #drawing new image
                x_pix,y_pix,x_rob,y_rob=GenerateRandomPosition(Erosion,r,xm,ym)
                Phantom_Mask = RotatedTriangle(a+s, x_pix, y_pix)
                CurrentImage=cv2.bitwise_xor(Phantom_Mask,Dish)
                CurrentImage=SetCurrentImage(Dish, Phantom, Erosion, CurrentImage)
                return x_rob,y_rob,CurrentImage
            else :
                Dish = np.zeros((img_size,img_size,1), dtype = "uint8") 
                cv2.circle(Dish, (r,r), (r),(255),-1)
                #exclude the center by a circle with a radius of 4mm
                cv2.circle(Dish,(r,r),((int)(0.004*10000)),(0),-1)
                #drawing the triangle
                Phantom=RotatedTriangle(a, r, r) 
                #img[:]=[(255,255,255)]
                Erosion=cv2.erode(Dish, Phantom)
                #drawing new image
                x_pix,y_pix,x_rob,y_rob=GenerateRandomPosition(Erosion,r,xm,ym)
                Phantom_Mask = RotatedTriangle(a+s, x_pix, y_pix)
                CurrentImage=cv2.bitwise_xor(Phantom_Mask,Dish)
                CurrentImage=SetCurrentImage(Dish, Phantom, Erosion, CurrentImage)
                return x_rob,y_rob,CurrentImage
        #_______________________________________________________________________________
        elif(Phantom.ClassName=="Rectangle"):
            #variables:
            #short side of the rectangle in mm transformed into Pixel (multiplied with 10000)
            a=int(Phantom.a*10000)
            #long side of the rectangle in mm transformed into Pixel (multiplied with 10000)
            b=int(Phantom.b*10000)
            if CurrentImage.size!=0:
                Dish = CurrentImage
                Phantom=RotatedRectangle(a+s,b+s,r,r)
                #drawing in the rectangle for the gripper
                Mask=RotatedRectangle(max_length,min_length,r,r)
                Phantom=cv2.bitwise_or(Phantom,Mask)
                Erosion=cv2.erode(Dish, Phantom)
                #drawing new image
                x_pix,y_pix,x_rob,y_rob=GenerateRandomPosition(Erosion,r,xm,ym)
                Phantom_Mask = RotatedRectangle(a,b, x_pix, y_pix)
                CurrentImage=cv2.bitwise_xor(Phantom_Mask,Dish)
                CurrentImage=SetCurrentImage(Dish, Phantom, Erosion, CurrentImage)
                return x_rob,y_rob,CurrentImage
            else :
                Dish = np.zeros((img_size,img_size,1), dtype = "uint8") 
                cv2.circle(Dish, (r,r), (r),(255),-1)
                #exclude the center by a circle with a radius of 4mm
                cv2.circle(Dish,(r,r),((int)(0.004*10000)),(0),-1)
                Phantom = RotatedRectangle(a,b,r,r)
                Erosion=cv2.erode(Dish, Phantom)
                #drawing new image
                x_pix,y_pix,x_rob,y_rob=GenerateRandomPosition(Erosion,r,xm,ym)
                #drawing the rectangle(Phantom)
                phantom_mask=RotatedRectangle(a,b,x_pix,y_pix)
                CurrentImage=cv2.bitwise_xor(Dish,phantom_mask)
                CurrentImage=SetCurrentImage(Dish, Phantom, Erosion, CurrentImage)
                return x_rob,y_rob,CurrentImage
         
#Klassen der Phantome          
class Phantom_Ellipse():
    def __init__(self,a,b,homeposition,rotation_Roboter=[0.0067,-3.141],Drehwinkel=0):
        self.ClassName="Ellipsis"
        #a is the short side of the ellips
        self.a=a
        #b is the long side of the elips
        self.b=b
        #rotation of the object
        self.rotation=np.deg2rad(0)
        #rotation for the Roboticarm
        self.rotation_Roboter=rotation_Roboter
        #position[x,y] of the object
        self.position=[0.5,0]
        self.homeposition=homeposition
        self.Drehwinkel=Drehwinkel
        self.plot = None
        self.CurrentImage= None
    #def __GetCenterpointFromImage__(self,Phantom,CurrentImage):
        #how do i get the centerpoints from the image
        #compare two images
        #object was moved or object stood in place as feedback
    def GetNewPositionPhantom(self,Shell,CurrentImage=np.array([]), dtype = "uint8"):
        self.CurrentImage=CurrentImage
        #zufällige rotation bestimmen (Hier muss ein Kreis in das 2D-Koordinaten-System gezeichnet werden, deswegen wird zur berechnung von ry die kreisfunktion verwendet)
        drehwinkel=np.round(np.random.uniform(0.5,179.5),3)
        #drehwinkel=115
        self.Drehwinkel=drehwinkel
        #drehwinkel=0
        rx1=np.deg2rad(drehwinkel)
        #rx1=0
        #rotation 
        ry1=-np.sqrt(np.square(np.pi)-np.square(rx1))
        self.rotation=[rx1,ry1]
        #Umwandeln der rotation in Roboterkoordinaten
        #startposition
        rx0 = 0.0067
        ry0 = -3.141
        #ausgehen von der startposition wird rx1 und rx2 für den neuen zufälligen Winkel bestimmt
        t=90-drehwinkel
        rxx=(t/360)*np.pi
        rxr=rx0*np.cos(rxx)-ry0*np.sin(rxx)
        ryr=rx0*np.sin(rxx)+np.cos(rxx)*ry0
        #rotation 
        self.rotation_Roboter=[np.abs(rxr),ryr*(np.sign(rxr))]
         #opencv- Computer Vision
        #genauigkeit acc ==> 1/acc mm genau
        x,y,CurrentImage=Shell.__GetPossibleCenterpoint__(self)
        self.position[0]=x
        self.position[1]=y
        self.CurrentImage=CurrentImage
        #print new position
        print("x= ",self.position[0],"y= ",self.position[1], self.rotation_Roboter,self.Drehwinkel)
  
    def GetNewPlotPhantom(self,Shell,PhantomPlot=None):    
        plot=Shell.__PlotInShell__(self,PhantomPlot)
        self.plot=plot          
class Phantom_Triangle():
    def __init__(self,a,b,homeposition,rotation_Roboter=[0.0067,-3.141],Drehwinkel=0):
        self.ClassName="Triangle"
        #a is the short side of the ellips
        self.a=a
        #b is the long side of the elips
        self.b=b
        #rotation of the object
        self.rotation=np.deg2rad(0)
        #rotation for the Roboticarm
        self.rotation_Roboter=rotation_Roboter
        #position[x,y] of the object
        self.position=[0.5,0]
        self.homeposition=homeposition
        self.Drehwinkel=Drehwinkel
        self.plot = None
        self.CurrentImage= None
        
    def GetNewPositionPhantom(self,Shell,CurrentImage=np.array([]), dtype = "uint8"):
        self.CurrentImage=CurrentImage
        #zufällige rotation bestimmen (Hier muss ein Kreis in das 2D-Koordinaten-System gezeichnet werden, deswegen wird zur berechnung von ry die kreisfunktion verwendet)
        drehwinkel=np.round(np.random.uniform(0.5,179.5),3)
        #drehwinkel=115
        self.Drehwinkel=drehwinkel
        #drehwinkel=0
        rx1=np.deg2rad(drehwinkel)
        #rx1=0
        #rotation 
        ry1=-np.sqrt(np.square(np.pi)-np.square(rx1))
        self.rotation=[rx1,ry1]
        #Umwandeln der rotation in Roboterkoordinaten
        #startposition
        rx0 = 0.0067
        ry0 = -3.141
        #ausgehen von der startposition wird rx1 und rx2 für den neuen zufälligen Winkel bestimmt
        t=90-drehwinkel
        rxx=(t/360)*np.pi
        rxr=rx0*np.cos(rxx)-ry0*np.sin(rxx)
        ryr=rx0*np.sin(rxx)+np.cos(rxx)*ry0
        #rotation 
        self.rotation_Roboter=[np.abs(rxr),ryr*(np.sign(rxr))]
         #opencv- Computer Vision
        #genauigkeit acc ==> 1/acc mm genau
        x,y,CurrentImage=Shell.__GetPossibleCenterpoint__(self)
        self.position[0]=x
        self.position[1]=y
        self.CurrentImage=CurrentImage
        #print new position
        print("x= ",self.position[0],"y= ",self.position[1], self.rotation_Roboter,self.Drehwinkel)
        
    def GetNewPlotPhantom(self,Shell,PhantomPlot=None):    
        plot=Shell.__PlotInShell__(self,PhantomPlot)
        self.plot=plot
        
class Phantom_Rectangle():
    def __init__(self,a,b,homeposition,rotation_Roboter=[0.0067,-3.141],Drehwinkel=0):
        self.ClassName="Rectangle"
        #a is the short side of the rectangle
        self.a=a
        #b is the long side of the rectangle
        self.b=b
        #rotation of the object
        self.rotation=np.deg2rad(0)
        #rotation for the Roboticarm
        self.rotation_Roboter=rotation_Roboter
        #position[x,y] of the object
        self.position=[0.5,0]
        self.homeposition=homeposition
        self.Drehwinkel=Drehwinkel
        self.plot = None
        self.CurrentImage= None
        
    def GetNewPositionPhantom(self,Shell,CurrentImage=np.array([]), dtype = "uint8"):
        self.CurrentImage=CurrentImage
        #zufällige rotation bestimmen (Hier muss ein Kreis in das 2D-Koordinaten-System gezeichnet werden, deswegen wird zur berechnung von ry die kreisfunktion verwendet)
        drehwinkel=np.round(np.random.uniform(0.5,179.5),3)
        #drehwinkel=115
        self.Drehwinkel=drehwinkel
        #drehwinkel=0
        rx1=np.deg2rad(drehwinkel)
        #rx1=0
        #rotation 
        ry1=-np.sqrt(np.square(np.pi)-np.square(rx1))
        self.rotation=[rx1,ry1]
        #Umwandeln der rotation in Roboterkoordinaten
        #startposition
        rx0 = 0.0067
        ry0 = -3.141
        #ausgehen von der startposition wird rx1 und rx2 für den neuen zufälligen Winkel bestimmt
        t=90-drehwinkel
        rxx=(t/360)*np.pi
        rxr=rx0*np.cos(rxx)-ry0*np.sin(rxx)
        ryr=rx0*np.sin(rxx)+np.cos(rxx)*ry0
        #rotation 
        self.rotation_Roboter=[np.abs(rxr),ryr*(np.sign(rxr))]
         #opencv- Computer Vision
        #genauigkeit acc ==> 1/acc mm genau
        x,y,CurrentImage=Shell.__GetPossibleCenterpoint__(self)
        self.position[0]=x
        self.position[1]=y
        self.CurrentImage=CurrentImage
        #print new position
        print("x= ",self.position[0],"y= ",self.position[1], self.rotation_Roboter,self.Drehwinkel)
#PLaceInShell?
    def GetNewPlotPhantom(self,Shell,PhantomPlot=None):    
        plot=Shell.__PlotInShell__(self,PhantomPlot)
        self.plot=plot
 
