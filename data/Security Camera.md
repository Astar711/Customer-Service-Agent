# Security Camera User Manual

## Camera Overview

This is a networked camera that is exceptionally simple to deploy and configure due to its integration into the dashboard and the use of cloud augmented edge storage. The MV family eliminates the complex and costly servers and video recorders required by traditional solutions, removing the limitations typically placed on video surveillance deployments.

---

## Package Contents

In addition to the MV camera, the following are provided:

<PIC:Security_Camera_01>
<PIC:Security_Camera_02>

---

## Pre-Installation Preparation

You should complete the following steps before going on-site to perform an installation.

### Configure Your Network in Dashboard

The following is a brief overview of the steps required to add a camera to your network. For detailed instructions about creating, configuring and managing camera networks, refer to the online documentation.

1. Log in to the website. If this is your first time, create a new account.
2. Find the network to which you plan to add your cameras or create a new network.
3. Add your cameras to your network. You will need your order number (found on your invoice) or the serial number of each camera, which looks like **Qxxx-xxxx-xxxx** and is found on the bottom of the unit.
4. Verify that the camera is now listed under **Cameras > Monitor > Cameras**.

---

### Check and Configure Firewall Settings

If a firewall is in place, it must allow outgoing connections on particular ports to particular IP addresses. The most current list of outbound ports and IP addresses for your particular organization can be found in the online documentation.

---

### DNS Configuration

Each camera will generate a unique domain name to allow for secured direct streaming functionality. These domain names resolve to an A record for the private IP address of the camera. Any public recursive DNS server will resolve this domain.

**For on-site DNS servers:** Please whitelist `*.devices.direct` or configure a conditional forwarder so that local domains are not appended to `*.devices.meraki.direct` and that these domain requests are forwarded.

---

### Assigning IP Addresses

**Important:** The camera does not support static IP assignment at this time. Camera units must be added to a subnet that uses DHCP and has available DHCP addresses to operate correctly.

---

## Installation Instructions

**Note:** Each camera comes with an instruction pamphlet within the box. This pamphlet contains detailed step-by-step guides and images to assist in the physical installation of the camera. A PDF of the pamphlet can be found online.

**Note:** During first-time setup, the camera will automatically update to the latest stable firmware. Some features may be unavailable until this automatic update is completed. This process may take up to 20 minutes due to enabling of whole disk encryption.

---

## Wall Mounting Instructions

For most mounting scenarios, the wall mount provides a quick, simple, and flexible means of mounting your device. The installation should be done in a few simple steps:

### Step 1
Leave the protective plastic sticker on the camera bubble.

<PIC:Manual33_0>

### Step 2
Use the template to determine mounting hole locations before screwing in the mount plate. Peel the backing from the mount template to stick it on the wall. Slide the camera onto the wall mount.

<PIC:Manual33_1>

### Step 3
Screw the mounting plate onto the wall in pre-determined locations. Use template holes marked with the letter "A" for standard wall mounting.

<PIC:Manual33_2>

### Step 4
Connect the PoE cable to the camera. For cords that will exit the top of the camera, loop the cable inside the camera as shown.

<PIC:Manual33_3>

### Step 5
Slide the camera over the top of the mount plate and slide down into the mount plate hooks. Secure with the safety screw.

<PIC:Manual33_4>

### Step 6
Turn the bubble counter-clockwise to unlock. Hinge the bubble off the body to remove.

<PIC:Manual33_5>

### Step 7
Pinch near the thumb screws and pull straight away from the camera to remove the lens guard.

<PIC:Manual33_6>

### Step 8 - Aim the Lens

Look through the camera on the Dashboard to fine-tune the picture.

**Camera movement ranges:**

| Movement | Range       |
| -------- | ----------- |
| Tilt     | 65 degrees  |
| Rotation | 350 degrees |
| Pan      | 350 degrees |

**Note:** The image can only be rotated by 180 degrees in software; no other adjustments can be made. Zoom and focus can be adjusted remotely and cannot be adjusted physically on the camera.

<PIC:Manual33_7>

### Step 9
Replace the lens guard and bubble. Turn the bubble clockwise to lock.

<PIC:Manual33_8>

### Step 10
Remove the protective plastic sticker. Check the LED function. Use the Dashboard to adjust camera focus and configure other settings.

<PIC:Manual33_9>

---

## T-rail Mounting Instructions

To mount your camera on a drop ceiling T-rail, use the included hardware. The hardware can be used to mount to most 9/16", 15/16", or 1-1/2" T-rails.

### Step 1
Using the dashed lines on the mount plate template as a guide, set the proper spacing of the clips.

<PIC:Manual33_10>

### Step 2
Tighten the set screws on the T-rail clips and secure them using a 5/64" (2 mm) hex key.

<PIC:Manual33_11>

### Step 3
Attach the mount plate to the T-rail clips using the mount plate holes (marked with a "G").

<PIC:Manual33_12>

### Step 4
Attach the T-rail clips to the T-rail by rotating them and snapping them into place as shown. The black foam pads should be compressed slightly after installation.

<PIC:Manual33_13>

### Hardware

Standard 6-32 x 4 mm T-rail screws

<PIC:Manual33_14>

### Modifications for Recessed T-rail

Refer to the original documentation for recessed T-rail modifications.

---

## Powering the Camera

Remove the cable guard and route the Ethernet cable from an active port on an **802.3af PoE switch** or **PoE injector**.

**Note:** Power over Ethernet supports a maximum cable length of **300 ft (100 m)**.

---

## LED Indicator

Your camera is equipped with an LED light on the front of the unit to convey information about system functionality and performance:

| LED State                          | Meaning                                            |
| ---------------------------------- | -------------------------------------------------- |
| Flashing Green (2-second interval) | MV is upgrading or initializing for the first time |
| Solid Green                        | MV is operating nominally                          |