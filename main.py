import math
import numpy as np
import pandas as pd

# Define constants (WGS 1984 constants for shape of the Earth)
SM_AXIS = 6378137.0                 # Semi-major axis (meters)
F_INV = 298.257222100882711         # Inverse flattening
F = 1 / F_INV
E2 = F * (2 - F)                    # Eccentricity squared

def deg_to_rad(deg):
    """
    Converts degrees to radian values
    Returns: radian value
    
    :param deg: Angle degree value
    """
    return deg * (math.pi / 180)

def parse_novatel_log(file):
    """
    Parses Novatel log file #BESTPOSA messages.
    Returns a Pandas dataframe with high precision coordinates calculated via standard deviation.

    :param file: log file to be referenced via filepath
    """
    data = []

    # Opens file from relative position (same folder) as 'f' for convenience
    with open(file, 'r') as f:
        for line in f:
            # We only care about BESTPOS log
            if '#BESTPOSA' in line:
                try:
                    # Splits into header and body based on semicolon 
                    header, body = line.split(';')
                    #splits body into individual values based on comma
                    fields = body.split(',')

                    # Extract status and position (indices 0 and 1 respectively)
                    status = fields[0]
                    position = fields[1]

                    # Only takes successful solutions (SOL_COMPUTED) outputted to precise values by filtering via NARROW_INT
                    # We ONLY want the highest accuracy data
                    if status == 'SOL_COMPUTED' and position == 'NARROW_INT':
                        lat = float(fields[2])
                        long = float(fields[3])
                        height = float(fields[4])

                        # Indices 7, 8, 9 are standard deviation, helpful to verify data quality
                        sd_lat = float(fields[7])
                        sd_long = float(fields[8])
                        sd_height = float(fields[9])

                        data.append([lat, long, height, sd_lat, sd_long, sd_height])
                
                # Goes to next line if unreadable
                except Exception:
                    continue
    
    # Create Pandas dataframe for easier calculations
    df = pd.DataFrame(data, columns=['Lat', 'Long', 'Height', 'SD_Lat', 'SD_Long', 'SD_Height'])
    return df

# Clue 1
def llh_to_ecef(lat_deg, long_deg, height):
    """
    Converts geodetic lat, long, height to cartesian x, y z
    Returns: Numpy array of x, y, z
    
    :param lat_deg: Degrees latitude
    :param long_deg: Degrees longitude
    :param height: Meters height
    """
    lat = deg_to_rad(lat_deg)
    long = deg_to_rad(long_deg)

    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    sin_long = math.sin(long)
    cos_long = math.cos(long)

    # Prime vertical radius of curvature calculation
    N = SM_AXIS / math.sqrt(1 - E2 * sin_lat**2)

    # Calculations for x, y, z values 
    x = (N + height) * cos_lat * cos_long
    y = (N + height) * cos_lat * sin_long
    z = (N * (1 - E2) + height) * sin_lat

    return np.array([x, y, z])

# Clue 1
def enu_to_ecef_vector(de, dn, du, lat_deg, long_deg):
    """
    Rotates a local (East, North, Up) vector into a global (dx, dy, dz) vector
    based on the origin's latitude and longitude. Note: d = Delta
    Returns: transpose of transformation vector (dx, dy, dz)
    
    :param de: Delta East; change in Easting
    :param dn: Delta North; change in Northing
    :param du: Delta Up, change in altitude/verticality
    :param lat_deg: Degrees latitude
    :param long_deg: Degrees longitude
    """
    lat = deg_to_rad(lat_deg)
    long = deg_to_rad(long_deg)

    slat, clat, slong, clong = math.sin(lat), math.cos(lat), math.sin(long), math.cos(long)

    # Rotation matrix: transpose of R_ECEF->ENU (defines how e, n, u, align with x, y, z)
    R_trans = np.array([
        [-slong, -slat*clong, clat*clong],
        [clong, -slat*slong, clat*slong],
        [0, clat, slat]
    ])

    enu_vector = np.array([de, dn, du])

    # Dot product to rotate
    return R_trans @ enu_vector

# Clue 3
def ecef_to_llh(ecef_coordinates):
    """
    Converts Earth centered coordinates to geodetic ones.
    Uses Bowring's iterative method
    Returns: lat, long, height - geodetic coordinate values.
    
    
    :param ecef_coordinates: Numpy array of ECEF coordinates
    """
    x = ecef_coordinates[0]
    y = ecef_coordinates[1]
    z = ecef_coordinates[2]

    # Calculates longitude using dual argument arctangent function
    long = math.atan2(y, x)

    # Calculates distance from Earth's rotation (Z) axis
    p = math.sqrt(x**2 + y**2)

    # Forms an initial guess for latitude and height using spherical approximation
    lat = math.atan2(z, p * (1-E2))
    height = 0

    # Iterates until millimeter precision achieved
    for i in range(10):
        slat = math.sin(lat)
        N = SM_AXIS / math.sqrt(1 - E2 * slat**2)
        h = p / math.cos(lat) - N
        # Precision down to the millimeter
        if abs(h - height) < 1e-3:
            break
        height = h
        lat = math.atan2(z, p *(1 - E2 * N / (N+height)))

    return lat * (180/math.pi), long * (180/math.pi), height

# Clue 4
def ecef_to_enu_local(ecef_target, ecef_ref, lat_ref, long_ref):
    """
    Converts target ECEF point to local ENU point based on reference point (origin)
    Returns: e, n, u - local ENU values for the target point

    :param ecef_target: Numpy array of target ECEF coordinates
    :param ecef_ref: Numpy array of reference ECEF coordinates
    :param lat_ref: Degrees latitude (reference)
    :param long_ref: Degrees longitude (reference)
    """
    dx, dy, dz = ecef_target - ecef_ref

    # Rotation matrix from local to global (copied from enu_to_ecef_vector)
    lat = deg_to_rad(lat_ref)
    long = deg_to_rad(long_ref)

    slat, clat, slong, clong = math.sin(lat), math.cos(lat), math.sin(long), math.cos(long)

    # Rotation matrix: transpose of R_ECEF->ENU (defines how e, n, u, align with x, y, z)
    R_trans = np.array([
        [-slong, -slat*clong, clat*clong],
        [clong, -slat*slong, clat*slong],
        [0, clat, slat]
    ])

    delta = ([dx, dy, dz])
    # Transposed due to reverse transformation
    enu = R_trans.T @ delta
    e, n, u = enu[0], enu[1], enu[2]
    
    return e, n, u

# Main Program - DPT Solutions

# Specifies location of file, should work with built in Python file handling as data in .gps file is just text
log_file = 'Console_2026-02-07_16-20-13.gps'

df = parse_novatel_log(log_file)

print(f'Total high precision data points found: {len(df)}')

# Proceeds to do calculations if dataframe has values in it
if not df.empty:
    # Calculate mean average to reduce error
    avg_lat = df['Lat'].mean()
    avg_long = df['Long'].mean()
    avg_height = df['Height'].mean()
    # Rename for easier referencing
    lat_a = avg_lat
    long_a = avg_long
    height_a = avg_height

    # Calculate standard deviation (low SD -> high confidence) and print details
    # Round per convention
    print('\nPoint A (origin):')
    print(f'Latitude: {lat_a:.11f}')
    print(f'Longitude: {long_a:.11f}')
    print(f'Height: {height_a:.4f}\n')

    print('Standard Deviation:')
    # Multiply by standard conversion factors to meters from deg lat, deg long
    print(f'Latitude: {df['Lat'].std()*111320:.4f} meters')
    print(f'Longitude: {df['Long'].std()*70000:.4f} meters')
    print(f'Height: {df['Height'].std():.4f} meters\n')
    
    # Print progress
    print(f'Point A location (LLH): {lat_a}, {long_a}, {height_a}')

    pos_a_ecef = llh_to_ecef(lat_a, long_a, height_a)

    # Clue 1 data from PDF
    bearing = 153.371958
    distance = 128.5967
    delta_h = -3.7103

    # Calculate local offsets\
    theta = deg_to_rad(bearing)
    de = distance * math.sin(theta)
    dn = distance * math.cos(theta)
    du = delta_h
    
    # Calculate location of point B
    # Get rotation matrix based on point A's coordinates and delta values
    a_to_b = enu_to_ecef_vector(de, dn, du, lat_a, long_a)
    # Add to point A in ECEF
    pos_b_ecef = pos_a_ecef + a_to_b
    
    # Convert point B to local ENU coordinates
    lat_b, long_b, height_b = ecef_to_llh(pos_b_ecef)
    print(f'Point B location (LLH): {lat_b}, {long_b}, {height_b}')

    # Clue 2 data from PDF
    dx_bc = -74.7377
    dy_bc = -69.2944
    dz_bc = -76.4427

    global_offset_bc = np.array([dx_bc, dy_bc, dz_bc])
    pos_c_ecef = pos_b_ecef + global_offset_bc
    lat_c, long_c, height_c = ecef_to_llh(pos_c_ecef)
    print(f'Point C location (LLH): {lat_c}, {long_c}, {height_c}')

    # Clue 3 data from PDF
    de_cd = 15.3513
    dn_cd = -131.4161
    du_cd = -1.5663

    # Create new ECEF vector at C
    ecef_vector_c = enu_to_ecef_vector(de_cd, dn_cd, du_cd, lat_c, long_c)

    # Calculate point D position in ECEF
    pos_d_ecef = pos_c_ecef + ecef_vector_c
    lat_d, long_d, height_d = ecef_to_llh(pos_d_ecef)
    print(f'Point D location (LLH): {lat_d}, {long_d}, {height_d}')

    # Clue 4 data from PDF
    bearing_de = 246.102478
    bearing_ep = 139.361144
    du_de = 1.1277
    p_local_e = 36.3253
    p_local_n = -505.2385

    # Convert point D to ENU and take local E and N values
    pos_d_enu = ecef_to_enu_local(pos_d_ecef, pos_a_ecef, lat_a, long_a)
    d_local_e = pos_d_enu[0]
    d_local_n = pos_d_enu[1]

    # Solve triangulation equation
    # Slope of lines, 1/tan as lines are in navigation plane instead of cartesian (cw rotation instead of ccw)
    m1 = 1 / math.tan(deg_to_rad(bearing_de))                            # Line D->E
    m2 = 1 / math.tan(deg_to_rad(bearing_ep + 180))                      # 180 added to reverse direction P->E

    # Solve for Easting - derived from slope point form of both lines equated
    easting_e = (m1*d_local_e - d_local_n - m2*p_local_e + p_local_n) / (m1 - m2)
    # Solve for dn and du
    northing_e = m1 * (easting_e - d_local_e) + d_local_n
    upping_e = pos_d_enu[2] + du_de

    # Takes E coordinates, converts to delta ECEF, adds with A, yields E in ECEF
    pos_e_ecef = pos_a_ecef + enu_to_ecef_vector(easting_e, northing_e, upping_e, lat_a, long_a)
    # Converts to and prints in LLH
    lat_e, long_e, height_e = ecef_to_llh(pos_e_ecef)
    print(f'Point E location (LLH): {lat_e}, {long_e}, {height_e}')

    # Clue 5 data from PDF
    s1_legacy = np.array([150.0, 225.0])
    s2_legacy = np.array([450.0, 600.0])
    s1_current = np.array([123.2447, 489.4949])
    s2_current = np.array([170.0614, 1063.8712])
    de_legacy = 33.6304
    dn_legacy = -151.2606
    du_legacy = -3.6288

    # Calculate distances to find scale factor (Pythagorean theorem)
    dist_legacy = math.sqrt((s2_legacy[0]-s1_legacy[0])**2 + (s2_legacy[1]-s1_legacy[1])**2)
    dist_current = math.sqrt((s2_current[0]-s1_current[0])**2 + (s2_current[1]-s1_current[1])**2)

    scale_factor = dist_current / dist_legacy

    # Calculate rotation angle via dual argument arctangent
    angle_legacy = math.atan2(s2_legacy[1]-s1_legacy[1], s2_legacy[0]-s1_legacy[0])
    angle_current = math.atan2(s2_current[1]-s1_current[1], s2_current[0]-s1_current[0])

    rotation_angle = angle_current - angle_legacy
    cos_ra = math.cos(rotation_angle)
    sin_ra = math.sin(rotation_angle)

    # Rotate and/or scale
    de_current = scale_factor * (de_legacy*cos_ra - dn_legacy*sin_ra)
    dn_current = scale_factor * (de_legacy*sin_ra + dn_legacy*cos_ra)
    # Stated in clue
    du_current =  du_legacy

    # Translate relative to E in ENU
    easting_f = easting_e + de_current
    northing_f = northing_e + dn_current
    upping_f= upping_e + du_current

    # Takes F coordinates, converts to delta ECEF, adds with A, yields E in ECEF
    pos_f_ecef = pos_a_ecef + enu_to_ecef_vector(easting_f, northing_f, upping_f, lat_a, long_a)
    # Converts to and prints in LLH
    lat_f, long_f, height_f = ecef_to_llh(pos_f_ecef)
    print(f'Point F location (LLH): {lat_f}, {long_f}, {height_f}')    

    # Clue 6 data from PDF
    s_fg = 126.6901
    s_dg = 168.5144
    du_fg = 3.8126

    # Restating D and F in local frame as circle distances
    x0, y0 = pos_d_enu[0], pos_d_enu[1]
    x1, y1 = easting_f, northing_f

    # Intersection of two circles
    distance_df = math.sqrt((x1 - x0)**2 + (y1 - y0)**2)

    # Line "a" is the distance from point D to the perpendicular line connecting the intersection points
    line_a = (s_dg**2 - s_fg**2 + distance_df**2) / (2*distance_df)
    
    # Line "h" is the distance from that line to either intersection point
    line_h = math.sqrt(s_dg**2 - line_a**2)

    # Points "x2" and "y2" are the coordinates of the intermediate point
    x2 = x0 + (line_a * (x1-x0)) / distance_df
    y2 = y0 + (line_a * (y1-y0)) / distance_df

    # Points "x3" and "y3" each have two possible values, the coordinates of which are the intersection points
    x3_1 = x2 + (line_h * (y1-y0)) / distance_df
    y3_1 = y2 - (line_h * (x1-x0)) / distance_df
    x3_2 = x2 - (line_h * (y1-y0)) / distance_df
    y3_2 = y2 + (line_h * (x1-x0)) / distance_df

    upping_g = upping_f + du_fg

    # This yields two possible points
    pos_g1_enu = np.array([x3_1, y3_1, upping_g])
    pos_g2_enu = np.array([x3_2, y3_2, upping_g])

    # Convert to ECEF
    pos_g1_ecef = pos_a_ecef + enu_to_ecef_vector(x3_1, y3_1, upping_g, lat_a, long_a)
    pos_g2_ecef = pos_a_ecef + enu_to_ecef_vector(x3_2, y3_2, upping_g, lat_a, long_a)

    # Convert to LLH
    lat_g1, long_g1, height_g1 = ecef_to_llh(pos_g1_ecef)
    lat_g2, long_g2, height_g2 = ecef_to_llh(pos_g2_ecef)

    # Print as LLH
    print(f'Point G1 location (LLH): {lat_g1}, {long_g1}, {height_g1}')
    print(f'Point G2 location (LLH): {lat_g2}, {long_g2}, {height_g2}')

# Raise error if no eligible files found
else:
    print('Error, no NARROW_INT solutions found.')
