# %%
import time
import math
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

# 1. Setup Connection
client = RemoteAPIClient()
sim = client.require('sim')

# 2. Start Simulation
sim.startSimulation()
print("Simulation Started")

# helper function for tranformation matrix
def transformMat(alpha, beta, gamma, tx, ty, tz):
    # 1. Individual Rotation Matrices (3x3)
    rotx = np.array([
        [1, 0, 0],
        [0, math.cos(alpha), -math.sin(alpha)],
        [0, math.sin(alpha),  math.cos(alpha)]
        ])
    roty = np.array([
        [ math.cos(beta), 0, math.sin(beta)],
        [0, 1, 0],
        [-math.sin(beta), 0, math.cos(beta)]
        ])
    rotz = np.array([
        [math.cos(gamma), -math.sin(gamma), 0],
        [math.sin(gamma),  math.cos(gamma), 0],
        [0,0,1]
        ])
    # 2. Total Rotation Matrix (R_total, 3x3)
    rot_total = np.matmul(rotx, roty)
    rot_total = np.matmul(rot_total, rotz)
    # 3. Translation Vector (t, 3x1)
    trans_vector = np.array([
                    [tx],
                    [ty],
                    [tz]
                    ])
    # 4. Create the 3x4 Transformation Matrix
    R_t_3x4  = np.hstack((rot_total, trans_vector))
    # 5. Create the Homogeneous Row [0 0 0 1] (1x4)
    homogeneous_row = np.array([[0, 0, 0, 1]])
    # 6. Vertically stack to create the 4x4 Homogeneous Transformation Matrix
    transform_matrix_4x4 = np.vstack((R_t_3x4, homogeneous_row))
    return transform_matrix_4x4


# 3. Simple Test: Post a message to CoppeliaSim status bar
sim.addLog(1, "Hello from Python!")
p3dx = sim.getObject("/PioneerP3DX")
p3dx_rw = sim.getObject("/PioneerP3DX/rightMotor")
p3dx_lw = sim.getObject("/PioneerP3DX/leftMotor")
LH_Handle = sim.getObject("/LH")
perp_Handle = sim.getObject("/Perp")
path_Handle = []
for i in range(0, 58):
    path_Handle.append(sim.getObject(f"/p[{i}]"))


sensor_handles = []
for i in range(1, 16): 
    sensor_handles.append(sim.getObject(f"/PioneerP3DX/ultrasonicSensor[{i}]"))

rw = 0.195/2
rb = 0.318/2
d = 0.05

dt = 0.01
x_dot_int = 0.0
y_dot_int = 0.0
gamma_int = 0.0

LH_distance = 0.8

# Arrays for plotting the map later
x_odom = []
y_odom = []
map_x = []
map_y = []

# %%
try:
    # 4. Main Loop 
    start_time = time.time()
    elapsed_prev = 0.0
    
    while (time.time() - start_time) < 107:
        
        # Example: Print elapsed time
        elapsed = time.time() - start_time
        # print(f"Running... {elapsed:.1f}s", end="\r")

        # time difference
        dt = elapsed - elapsed_prev
        elapsed_prev = elapsed

        # Get Pose of p3dx
        p3dx_position = sim.getObjectPosition(p3dx, sim.handle_world)
        p3dx_orientation = sim.getObjectOrientation(p3dx, sim.handle_world)
        
        # Save robot position for path plotting
        x_odom.append(p3dx_position[0])
        y_odom.append(p3dx_position[1])

        # --- MAPPING: Read Sensors ---
        for sensor in sensor_handles:
            res, dist, point, obj, n = sim.readProximitySensor(sensor)
            if res > 0:
                # 'point' is relative to the sensor. We need to convert it to world coordinates to map it.
                sensor_matrix = sim.getObjectMatrix(sensor, sim.handle_world)
                px, py, pz = point
                # Apply transformation matrix to get world X and Y
                world_x = sensor_matrix[0]*px + sensor_matrix[1]*py + sensor_matrix[2]*pz + sensor_matrix[3]
                world_y = sensor_matrix[4]*px + sensor_matrix[5]*py + sensor_matrix[6]*pz + sensor_matrix[7]
                map_x.append(world_x)
                map_y.append(world_y)

        #  Calculate LH position wrt the world
        LH_position_to_world = transformMat(0, 0, p3dx_orientation[2], p3dx_position[0], p3dx_position[1], p3dx_position[2]) @ np.array([[LH_distance], [0], [0], [1]])
        # delete 4th component
        LH_position_to_world = LH_position_to_world[:3, :]

        # Get path points positions
        path_points = []
        for i in range(len(path_Handle)):
            path_point_position = sim.getObjectPosition(path_Handle[i], sim.handle_world)
            path_points.append(path_point_position)
        
        # Create list of A->B vectors (Path Segments)
        vec_AB = []
        for i in range(len(path_points)-1):
            vec = np.array(path_points[i+1]).reshape(3,1) - np.array(path_points[i]).reshape(3,1)
            vec_AB.append(vec)
        # Close the loop
        vec = np.array(path_points[0]).reshape(3,1) - np.array(path_points[-1]).reshape(3,1)
        vec_AB.append(vec) 
        
        # Create list of A->LH vectors
        vec_ALH = []
        for i in range(len(path_points)):
            A = np.array(path_points[i]).reshape(3,1)
            vec_ALH.append(LH_position_to_world - A)
            
        # Project ALH on AB to find scalar projection point
        scalar_proj_points = []
        for i in range(len(vec_AB)):
            ALH = vec_ALH[i]
            AB = vec_AB[i]
            
            dot_num = np.dot(ALH.T, AB).item()
            dot_den = np.dot(AB.T, AB).item()
            
            if dot_den == 0:
                scalar_proj = 0
            else:
                scalar_proj = dot_num / dot_den
            
            # Clamp to keep the projection strictly on the segment between points
            if scalar_proj < 0:
                scalar_proj = 0
            elif scalar_proj > 1:
                scalar_proj = 1
                
            A = np.array(path_points[i]).reshape(3,1)
            scalar_proj_point = A + (scalar_proj) * AB
            scalar_proj_points.append(scalar_proj_point)
                    
# Find closest scalar projection point to LH
        closest_index = 0
        min_distance = float('inf')
        for i in range(len(scalar_proj_points)):
            dx = scalar_proj_points[i][0, 0] - LH_position_to_world[0, 0]
            dy = scalar_proj_points[i][1, 0] - LH_position_to_world[1, 0]
            distance = math.sqrt(dx**2 + dy**2)
            
 
            if distance < min_distance:
                min_distance = distance
                closest_index = i

        # Desired position
        desired_position = scalar_proj_points[closest_index]

        # Transformation matrix robot w.r.t world (Using Z angle rotation)
        T_world_robot = transformMat(0,0, p3dx_orientation[2], p3dx_position[0], p3dx_position[1], p3dx_position[2])
        # Desired position wrt robot
        desired_position_wrt_robot = np.linalg.inv(T_world_robot) @ np.append(desired_position, np.array([[1]]), axis=0)
        desired_position_wrt_robot = desired_position_wrt_robot[:3, :]


# Error calculation
        ed = math.sqrt(desired_position_wrt_robot[0, 0]**2 + desired_position_wrt_robot[1, 0]**2)
        eh = math.atan2(desired_position_wrt_robot[1, 0], desired_position_wrt_robot[0, 0])

  
        # 1. Set kecepatan maju konstan
        vx = 0.2 
        
        # 2. Hitung kecepatan putar menggunakan rumus matematika Pure Pursuit
        if ed > 0.01:
            wx = (2.0 * vx * math.sin(eh)) / ed
        else:
            wx = 0.0
            
        # 3. Batasi kecepatan motor agar tidak ngaco
        wx = max(min(wx, 1.5), -1.5)

        # calc wheel speeds
        wr_vel = (vx + (rb * wx)) / rw   
        wl_vel = (vx - (rb * wx)) / rw

        # Actuate wheel speeds
        sim.setJointTargetVelocity(p3dx_rw, wr_vel)
        sim.setJointTargetVelocity(p3dx_lw, wl_vel)
        sim.addLog(1, wr_vel, wl_vel)

        # Set position of LookAhead (LH) and perpendicular markers
        sim.setObjectPosition(LH_Handle, sim.handle_world, LH_position_to_world.flatten().tolist())
        sim.setObjectPosition(perp_Handle, sim.handle_world, desired_position.flatten().tolist())
        
finally:
    # 5. Stop Simulation safely
    # Stop motors just in case
    sim.setJointTargetVelocity(p3dx_rw, 0)
    sim.setJointTargetVelocity(p3dx_lw, 0)
    sim.stopSimulation()
    print("\nSimulation Stopped")

# 6. Plot the resulting Map and Path
plt.figure(figsize=(10, 10))
plt.scatter(map_x, map_y, s=2, c='red', label='Obstacle Hits (Sensor Map)')
plt.plot(x_odom, y_odom, c='blue', linewidth=2, label='Robot Trajectory')
plt.title('Environment Map and Robot Path')
plt.xlabel('X (World Coordinates)')
plt.ylabel('Y (World Coordinates)')
plt.legend()
plt.grid(True)
plt.axis('equal')
plt.show()

# %%