import calfem.geometry as cfg
import calfem.mesh as cfm
import calfem.utils as cfu
import matplotlib as mpl
import matplotlib.pyplot as plt
mpl.use('TkAgg')
import calfem.vis_mpl as cfv
import numpy as np
import calfem.core as cfc

#Mesh data
el_sizef = 0.05
el_type = 2
dofs_pn = 1

# boundary markers
MARKER_Q_in=1
MARKER_Q_ut=2
MARKER_Convetion=3
Marker_Ti=4
Marker_CuCr=5

#konstanter
Q_in = 5000
Q_ut = -1000
alpha = 50
Tinf = 293


def generate_mesh(show_geometry: bool):
    # initialize mesh
    g = cfg.geometry()
    k = 1.4+np.sqrt(0.05)
    
    # add points
    g.point([0, 0], 0)
    g.point([0.7, 0], 1)
    g.point([0.7, 0.3], 2)
    g.point([1.4, 0.3], 3)
    g.point([1.4, 0], 4)
    g.point([k, 0.2], 5)
    g.point([2, 0.2], 6)
    g.point([3.5, 0], 7)
    g.point([2.5,0],8) ## Punkt på liten elips
    g.point([3.5, 0.9], 9)
    g.point([3.5, 1.1], 10)
    g.point([3.5-1.7*np.sqrt(1-(0.5*0.5/(1.1*1.1))), 0.5], 11)
    g.point([1.4,0.5],12)
    g.point([0, 0.5], 13)
    
    # define lines / circle segments

    g.spline([0, 1], 1, )
    g.spline([1, 2], 2, MARKER_Q_in)
    g.spline([2, 3], 3, MARKER_Q_in)
    g.circle([3, 4, 5], 4, MARKER_Q_in)
    g.spline([5, 6], 5, MARKER_Q_in)
    g.ellipse([6,7,8,9], 6, MARKER_Q_in)
    g.spline([9,10],7, MARKER_Convetion)
    g.ellipse([10,7,8,11], 8, MARKER_Convetion)
    g.spline([11, 12], 9, MARKER_Convetion)
    g.spline([12, 13], 10, MARKER_Q_ut)
    g.spline([13, 0], 11, MARKER_Q_ut)
    g.spline([3,12],12)

    
   
    # define surface
    g.surface([1, 2, 3,12,10,11], marker=Marker_Ti)
    g.surface([4, 5, 6,7,8,9,12],marker=Marker_CuCr)

    #cfv.draw_geometry(g)
    #cfv.showAndWait()

    # generate mesh
    mesh = cfm.GmshMesh(g)
    mesh.el_size_factor = el_sizef
    mesh.el_type = el_type
    mesh.dofs_per_node = dofs_pn
    mesh.return_boundary_elements = True
    coords, edof, dofs, bdofs, element_markers,boundary_elements  = mesh.create()
# Draw the mesh.
    """""
    cfv.figure()
    cfv.drawMesh(
    coords=coords,
    edof=edof,
    dofs_per_node=dofs_pn,
    el_type=el_type,
    filled=True,
    title="Example 01"
        )
    cfv.showAndWait()
        """""
    # Boundary Conditions
    bc, bc_value = np.array([], 'i'), np.array([], 'f')
    #bc, bc_value = cfu.applybc(bdofs, bc, bc_value, MARKER_Q_in, -5000, 0) ## Ändra 0 ifall vi har andra BC i andra dimensioner. 
   # bc, bc_value = cfu.applybc(bdofs, bc, bc_value, MARKER_Q_ut, 1000, 0)##
   # bc, bc_value = cfu.applybc(bdofs, bc, bc_value, MARKER_Convetion, 1000, 0)##

    # return
    return (coords, edof, dofs, bdofs, bc, bc_value, element_markers, boundary_elements)


coord, edof, dofs, bdofs, bc, bc_value, element_markers, boundary_elements= generate_mesh(show_geometry=False)

f_boundary_flux = np.zeros((len(dofs),1)) ## Ändra sen eller bör det bara Fb? Vi beräknar bara värden på Neumann längs randen. Vi har inte last någon ananstans 
fc = np.zeros((len(dofs), len(dofs)))


#print (edges)
for marker,elements in boundary_elements.items():
    for be in elements:
        n1,n2 = be['node-number-list']
        i, j = int(n1)-1, int(n2)-1  # unpack node indices
        x1, y1 = coord[i]
        x2, y2 = coord[j]
        # Beräkna längden av linjeelementet (kantens längd)
        deltaL = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
        dofs_e =[i,j]

        if marker == MARKER_Q_in:
            # Lokal lastvektor för randflöde (Neumann-villkor)
            fe_local = Q_in * deltaL / 2.0 * np.array([[1], [1]])

            # Montera in den lokala vektorn i globala lastvektorn
            ##fe[i] += fe_local[0]
            ##fe[j] += fe_local[1]
            for m in range (2):
                f_boundary_flux[dofs_e[m]] += fe_local[m]

        if marker == MARKER_Q_ut:
            # Lokal lastvektor för randflöde (Neumann-villkor)
            fe_local = Q_ut * deltaL / 2.0 * np.array([[1], [1]])

            # Montera in den lokala vektorn i globala lastvektorn
            ##fe[i] += fe_local[0]
            ##fe[j] += fe_local[1]
            for m in range (2):
                f_boundary_flux[dofs_e[m]] += fe_local[m]

        if marker == MARKER_Convetion:

            # Lokal lastvektor för randflöde (Neumann-villkor)
            fe_local = Tinf * alpha * deltaL / 2 * np.array([[1], [1]])
            fc_local = alpha * deltaL / 6 * np.array([[2, 1], [1, 2]])
            # Montera in den lokala vektorn i globala lastvektorn

            #fe[n1] += fe_local[0]
            #fe[n2] += fe_local[1]

            for m in range (2):
                f_boundary_flux[dofs_e[m]] += fe_local[m]
                for n in range (2):
                    fc[dofs_e[m],dofs_e[n]] += fc_local[m,n]


K = np.zeros((len(dofs),len(dofs)))
ex,ey = cfc.coordxtr (edof,coord,dofs)
t=[1] ## Tjocklek
D_Ti = 12*np.eye(2)
D_CuCr= 323*np.eye(2)
#print(element_markers)
#print(fe)
#print(len(dofs))
#print(len(edof),len(element_markers))

for i in range(len(edof)):

    if(element_markers[i]== Marker_Ti):
        K1 = cfc.flw2te(ex[i],ey[i],t, D_Ti)
        K = cfc.assem(edof[i],K,K1)
    
    else: # element_markers[i]== Marker_CuCr)
        K1 = cfc.flw2te(ex[i],ey[i],t, D_CuCr)
        K = cfc.assem(edof[i],K,K1)


K = K+fc
a,r = cfc.solveq(K,f_boundary_flux, bc, bc_value)
#print(K)


# Calculate the average temperatures in an element from nodal temperatures
element_temperatures = np.zeros(len(edof))
for i, ed in enumerate(edof):
    element_temperatures[i] = np.mean(a[ed - 1])  # zeroe-based indexing



############### Hör börjar part b###########

T_0 = 293 # Initial temp 
rho_Ti = 4540 # Density Ti
rho_CuCr= 8890 # Density CuCr
c_Ti = 590 # Specific heat Ti
c_CuCr= 377 # specific heat CuCr

def plantml(ex: np.array, ey: np.array, s: float):  # method to calculate the element C matrix in transient heat flow (given by instructions)
    """
    Computes the integral of the form-functions over a 3-node triangle element
    Me = int(s*N^T*N)dA
    Inputs:
    ex: element x-coordinates
    ey: element y-coordinates
    s: constant scalar, e.g. density*thickness
    Outputs:
    Me: integrated element matrix
    """
    if not ex.shape == (3,) or not ey.shape == (3,):
        raise Exception("Incorrect shape of ex or ey: {0}, {1} but should be (3,)".format(ex.shape, ey.shape))
    # Compute element area
    Cmat = np.vstack((np.ones((3, )), ex, ey))
    A = np.linalg.det(Cmat)/2
    # Set up quadrature
    g1 = [0.5, 0.0, 0.5]
    g2 = [0.5, 0.5, 0.0]
    g3 = [0.0, 0.5, 0.5]
    w = (1/3)
    # Perform numerical integration
    Me = np.zeros((3, 3))
    for i in range(0, 3):
        Me += w*np.array([
        [g1[i]**2, g1[i]*g2[i], g1[i]*g3[i]],
        [g2[i]*g1[i], g2[i]**2, g2[i]*g3[i]],
        [g3[i]*g1[i], g3[i]*g2[i], g3[i]**2]])
    Me *= A*s
    return Me

def plot(a, time): # To plot the temeprautre at diffrent times

    cfv.figure()
    cfv.draw_element_values(
        element_temperatures, # Element temperatures
        coord,
        edof,
        dofs_per_node=dofs_pn,
        el_type=el_type,
        title=f"Transient temperature distribution after {time:.0f} min"
    )

    plt.xlabel("X [m]") 
    plt.ylabel("Y [m]")
    cfv.colorbar()
    cfv.showAndWait()

C = np.zeros((len(dofs),len(dofs))) # C-matrix for transient heat flow

# Assemble of the C-matrix
for i in range(len(edof)):

    if(element_markers[i]== Marker_Ti):
        Ce = plantml(ex[i],ey[i], rho_Ti*c_Ti)
        C = cfc.assem(edof[i],C,Ce)
    
    else: # element_markers[i]== Marker_CuCr)
        Ce = plantml(ex[i],ey[i], rho_CuCr*c_CuCr)
        C = cfc.assem(edof[i],C,Ce)

delta_time = 600 # time step
K_transient=C+K*delta_time # Stiffness with transient
a= T_0*np.ones((len(dofs),1)) # Nodal temp at t=0

# vector for plottnig max and min temp for each time step 
max_T= []
min_T= []  

# Implcit euler time step during 60 min
for i in range(6):
   f = np.matmul(C, a) + f_boundary_flux*delta_time # Force vector
   a,r = cfc.solveq(K_transient,f,bc,bc_value) # Updated nodal temperatures
   plot(a,(i+1)*10) # Time passed
   max_T.append(np.max(a))
   min_T.append(np.min(a))

print(max_T)
print(min_T)

# Plot the max and min temperatures during the first 60 min
time = np.linspace(10, 60, 6)
plt.figure(figsize=(8, 5))
plt.plot(time, max_T, label='Max temperature', marker='o')
plt.plot(time, min_T, label='Min temperature', marker='x')
plt.title('Maximum and minimum temperature during 24 hours')
plt.xlabel('Time [hour]')
plt.ylabel('Temperature [K]')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()