#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr  5 15:22:26 2022

@author: achim
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
import os

#conda update --all

#conda update anaconda-navigator  
#conda update navigator-updater  

#pip3 install opencv-python

drum_diameter = 128                   # diameter of drum (measured)
drum_wall = 5.45                       # width of the drums wall (measured)


def newPlot(image,title=None):
    '''
    plots image using pyplot and adds optional title
    '''
    plt.figure(dpi=300)
    plt.imshow(image, cmap = 'gray', vmin=0, vmax=255)
    #plt.imshow(image, cmap = 'gray')
    plt.title(title) if title else None
    
    
def evaluate_img(imfile, debug=False):
    imfile = str(imfile)
    # set debug=True to outut intermediate images
        
    ###############################
    #% Step A: Read image, binarize and do some cleanup
    
    #read image
    img = cv2.imread(imfile, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise OSError("Cannot read image: " + imfile)
    if debug:
        newPlot(img,"Startbild")
    
    img = cv2.GaussianBlur(img,(11,11),0)
    
    # Binarisation:
    retval, img_bin = cv2.threshold(img,0,255,cv2.THRESH_BINARY | cv2.THRESH_OTSU )
    
    # geht nicht, bitte löschen:
   #img_bin = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
        
        
    if debug:
        newPlot(img_bin,"binarized image")
    
    # clean up small patches
    Kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(20,20))
    cleaned = cv2.morphologyEx(img_bin, cv2.MORPH_OPEN, Kernel)
    if debug:
        newPlot(cleaned,"opened image (20px)")
    
    
    ###############################
    #% Step B: Find the smallest circle enclosing the black area (the sample container)
    # find contours
    contours, _ = cv2.findContours(255-cleaned,                # binarisiertes Bild
                                   cv2.RETR_EXTERNAL,       # nur äußerste Objektgrenze zurückgeben
                                   cv2.CHAIN_APPROX_SIMPLE) # Reduziere die Objektpunkte auf möglichst wenig Eckpunkte
                                                                  # cv2.CHAIN_APPROX_NONE für alle Punkte der Umrandung
    
    
    if not contours:
        raise ValueError("No dish/electrode contours detected")
    areas = np.array([cv2.contourArea(contour) for contour in contours])
    max_index = np.where(areas == max(areas))[0][0]
    
    if not len(contours)==1:
        print ("found {:d} objects, expected one. Choose biggest one".format(len(contours)))
        # Note to self: maybe chose largest object?
    contour = contours[max_index]
    
    # calculate enclosing circle
    (x,y), radius = cv2.minEnclosingCircle(contour)
    center = (int(x),int(y))
    radius = int(radius)
    
    
    ###############################
    #% Step C: Calculate the scaling (px/mm) and the inner radius of the container
    pix_per_mm = 2*radius/drum_diameter     # scaling factor
    print("Scaling: {:.2f} px/mm".format(pix_per_mm))
    
    radius_ROI = int(radius - drum_wall*pix_per_mm)
    
    # mask out non important stuff and set region outside drum to value 127
    mask = np.zeros(img.shape, dtype=np.uint8)
    mask = cv2.circle(mask, center, radius_ROI, 255, -1)
    cleaned_masked = cv2.multiply(cleaned, mask)
    cleaned_masked = cv2.add(cleaned_masked, (255-mask)>>1)
    if debug:
        newPlot(cleaned_masked,"masked image")
    
    
    ###############################
    #% Step D: obtain electrode positions and rotate the image
    # 1: mask only electrode markers:
    mask = np.zeros(img.shape, dtype=np.uint8)
    mask = cv2.circle(mask, center, radius, 255, -1)
    mask = cv2.circle(mask, center, radius_ROI, 0, -1)
    electrode_masked = cv2.multiply(cleaned, mask)
    if debug:
        newPlot(electrode_masked,"electrode image")
    
    #2 clean up image
    Kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(20,20))
    electrode_cleaned = cv2.morphologyEx(electrode_masked, cv2.MORPH_OPEN, Kernel)
    if debug:
        newPlot(electrode_cleaned,"electrode image")
    
    #3 find patches
    contours, _ = cv2.findContours(electrode_cleaned,       # binarisiertes Bild
                                   cv2.RETR_EXTERNAL,       # nur äußerste Objektgrenze zurückgeben
                                   cv2.CHAIN_APPROX_SIMPLE) # Reduziere die Objektpunkte auf möglichst wenig Eckpunkte
                                                            
    if not len(contours)==16:
        raise ValueError("Expected 16 electrode markers, found {}".format(len(contours)))
    
    #4 find largest patch
    if not contours:
        raise ValueError("No dish/electrode contours detected")
    areas = np.array([cv2.contourArea(contour) for contour in contours])
    max_index = np.where(areas == max(areas))[0][0]
    
    #5 position of largest patch:
    moment = cv2.moments(contours[max_index]) # calc. statistical moments
    if moment["m00"] == 0:
        raise ValueError("Degenerate electrode marker")
    cx = int(moment['m10']/moment['m00'])
    cy = int(moment['m01']/moment['m00'])
    patch = (cx, cy)
    
    #6 calculate angle
    # Preserve archived orientation modulo 180 degrees; electrode identity remains a calibration task.
    phi = (np.arctan2(patch[0]-center[0],patch[1]-center[1])+np.pi/2)%np.pi-np.pi/2
    phi_deg = -phi/np.pi*180
    
    print ("Rotate image {:.2f}°".format(phi_deg))
    
    #7 rotate image
    # for verification only:
    if debug:
        cleaned_masked_rot = ndimage.rotate(img, phi_deg, reshape=False)
        newPlot(cleaned_masked_rot,"Rotated")
    
    # crop image and rotate
    crop = cleaned_masked[center[1]-radius_ROI:center[1]+radius_ROI, center[0]-radius_ROI:center[0]+radius_ROI]
    if crop.size == 0 or crop.shape != (2*radius_ROI,2*radius_ROI):
        raise ValueError("Dish ROI is outside the image")
    crop_rot = ndimage.rotate(crop, phi_deg, reshape=False, cval=127)
    if debug:
        newPlot(crop_rot,"ROI image")
        
    # other way (opencv):
    # crop = cleaned_masked[center[1]-radius_ROI:center[1]+radius_ROI, center[0]-radius_ROI:center[0]+radius_ROI]
    # h, w = crop.shape
    # rot_center = (w/2, h/2)
    # rotate_matrix = cv2.getRotationMatrix2D(center=rot_center, angle=phi_deg, scale=1)
    # crop_rot = cv2.warpAffine(crop, rotate_matrix, (w, h), borderValue=127)
    # newPlot(crop_rot,"ROI image, CV2")
    
    
    ###############################
    #% Step E: draw important features in original image for documentation
    # draw in original image:
    out_RGB = cv2.imread(imfile)
    
    cv2.circle(out_RGB, center, radius,     (255,0,0),   10)
    cv2.circle(out_RGB, center, radius_ROI, (0,255,0),   10)
    cv2.circle(out_RGB, patch,  70,         (32,32,255), 20)
    cv2.drawMarker(out_RGB, center, (0,255,0), markerType=cv2.MARKER_STAR, markerSize=50, thickness=2, line_type=cv2.LINE_AA)
    cv2.drawMarker(out_RGB, patch,  (0,0,255), markerType=cv2.MARKER_STAR, markerSize=20, thickness=2, line_type=cv2.LINE_AA)
    if debug:
        newPlot(out_RGB,"evaluated image")
    
    
    ###############################
    #% Step F: Save results
    
    img_no = int(imfile.split("_")[-1].split(".")[0])
    path = os.path.dirname(imfile)
    path_ext = "Evaluation"
    os.makedirs(os.path.join(path,path_ext),exist_ok=True)
    
    phantom = "EIT_{:03d}_phantom.png".format(img_no)
    phantom_file = os.path.join(path, path_ext, phantom)
    plt.imsave(phantom_file, crop_rot, cmap="gray")
    
    annotated = "EIT_{:03d}_annotated.jpg".format(img_no)
    annotated_file = os.path.join(path, path_ext, annotated)
    plt.imsave(annotated_file, cv2.cvtColor(out_RGB, cv2.COLOR_BGR2RGB))
    if not debug:
        plt.close("all")
    return phantom_file



