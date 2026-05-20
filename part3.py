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
el_sizef = 0.04
el_type = 2
dofs_pn = 1

# boundary markers
MARKER_P0=1
MARKER_U0=2
MARKER_t0=3
Marker_Ti=4
Marker_CuCr=5

#konstanter
Q_in = 5000
Q_ut = -1000
alpha = 50
Tinf = 293
T_0 = 293
rho_Ti = 4540
rho_CuCr= 8890
c_Ti = 590
c_CuCr= 377


def generate_mesh(show_geometry: bool, dofs_per_node: int):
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
    g.spline([1, 2], 2, MARKER_P0)
    g.spline([2, 3], 3, MARKER_P0)
    g.circle([3, 4, 5], 4, MARKER_P0)
    g.spline([5, 6], 5, MARKER_P0)
    g.ellipse([6,7,8,9], 6, MARKER_P0)
    g.spline([9,10],7, MARKER_t0)
    g.ellipse([10,7,8,11], 8, MARKER_t0)
    g.spline([11, 12], 9, MARKER_t0)
    g.spline([12, 13], 10, MARKER_U0)
    g.spline([13, 0], 11, MARKER_U0)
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
    mesh.dofs_per_node = dofs_per_node
    mesh.return_boundary_elements = True
    coords, edof, dofs, bdofs, element_markers,boundary_elements  = mesh.create()

    # Boundary Conditions
    bc, bc_value = np.array([], 'i'), np.array([], 'f')
    #bc, bc_value = cfu.applybc(bdofs, bc, bc_value, MARKER_U0, U0, 0) ## Dirichlet vilkor U=0, men det funkar inte för temp. 

    # return
    return (coords, edof, dofs, bdofs, bc, bc_value, element_markers, boundary_elements)


coord, edof, dofs, bdofs, bc, bc_value, element_markers, boundary_elements= generate_mesh(show_geometry=False, dofs_per_node=dofs_pn)

f_P_0 = np.zeros((len(dofs),1)) ## Ändra sen eller bör det bara Fb? Vi beräknar bara värden på Neumann längs randen. Vi har inte last någon ananstans 
fc = np.zeros((len(dofs), len(dofs)))




K = np.zeros((len(dofs),len(dofs)))
ex,ey = cfc.coordxtr (edof,coord,dofs)
t=[1] ## Tjocklek
 # Ptype (plain-strain), thickness. Behövs i plante

D_Ti = 12*np.eye(2)
D_CuCr= 323*np.eye(2)
#print(D_CuCr_strain)
#print(1-P_numb_CuCr)
for marker,elements in boundary_elements.items():
    for be in elements:
        n1,n2 = be['node-number-list']
        i, j = int(n1)-1, int(n2)-1  # unpack node indices
        x1, y1 = coord[i]
        x2, y2 = coord[j]
        # Beräkna längden av linjeelementet (kantens längd)
        deltaL = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
        dofs_e =[i,j]

        if marker == MARKER_P0:
            # Lokal lastvektor för randflöde (Neumann-villkor)
            fe_local = Q_in * deltaL / 2.0 * np.array([[1], [1]])

            # Montera in den lokala vektorn i globala lastvektorn
            for m in range (2):
                f_P_0[dofs_e[m]] += fe_local[m]

        if marker == MARKER_U0:
            # Lokal lastvektor för randflöde (Neumann-villkor)
            fe_local = Q_ut * deltaL / 2.0 * np.array([[1], [1]])

            # Montera in den lokala vektorn i globala lastvektorn
            for m in range (2):
                f_P_0[dofs_e[m]] += fe_local[m]

        if marker == MARKER_t0:

            # Lokal lastvektor för randflöde (Neumann-villkor)
            fe_local = Tinf * alpha * deltaL / 2 * np.array([[1], [1]])
            fc_local = alpha * deltaL / 6 * np.array([[2, 1], [1, 2]])
            # Montera in den lokala vektorn i globala lastvektorn

            for m in range (2):
                f_P_0[dofs_e[m]] += fe_local[m]
                for n in range (2):
                    fc[dofs_e[m],dofs_e[n]] += fc_local[m,n]
for i in range(len(edof)):

    if(element_markers[i]== Marker_Ti):
        K1 = cfc.flw2te(ex[i],ey[i],t, D_Ti)
        K = cfc.assem(edof[i],K,K1)
    
    else: # element_markers[i]== Marker_CuCr)
        K1 = cfc.flw2te(ex[i],ey[i],t, D_CuCr)
        K = cfc.assem(edof[i],K,K1)


K = K+fc
#a,r = cfc.solveq(K,fe, bc, bc_value)


def plot(a):

    # Beräkna medeltemperatur per element
    element_temperatures = np.zeros(len(edof))
    for i, ed in enumerate(edof):
        element_temperatures[i] = np.mean(a[ed - 1])  # ed innehåller nodindex +1

    # Rita temperaturplott
    cfv.figure()
    cfv.draw_element_values(
        element_temperatures,
        coord,
        edof,
        dofs_per_node=dofs_pn,
        el_type=el_type,
        title="Medeltemperatur per element"
    )
    cfv.colorbar()
    cfv.showAndWait()


def plantml(ex: np.array, ey: np.array, s: float):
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

C = np.zeros((len(dofs),len(dofs)))

for i in range(len(edof)):

    if(element_markers[i]== Marker_Ti):
        C1 = plantml(ex[i],ey[i], rho_Ti*c_Ti)
        C = cfc.assem(edof[i],C,C1)
    
    else: # element_markers[i]== Marker_CuCr)
        C1 = plantml(ex[i],ey[i], rho_CuCr*c_CuCr)
        C = cfc.assem(edof[i],C,C1)


delta_time = 600
K_transient=C+K*delta_time


############ Här börjar part 3 ########
# Plot for the surface normlas according to the boundary at P_0
# now the markers are set to be 
"""
MARKER_P0 = MARKER_Q_IN
MARKER_U0 = MARKER_Q_OUT
MARKER_T0 = MARKER_Q_CONVECTION
"""

P0 = 1*10**6 # pressure condition
U0=0 #essential boundary condition displacement 
E_modul_Ti=108*10**9 # Young's modulus Ti
E_modul_CuCr=139*10**9 # Young's modulus CuCr
P_numb_Ti=0.22 # Poisson's number Ti
P_numb_CuCr=0.18 # Poisson's number CuCr
alpha_exp_Ti=8.8*10**(-6) # Expansion coeff. Ti
alpha_exp_CuCr=17*10**(-6) # Expansion coeff. CuCr
D_Ti_strain = cfc.hooke(2,E_modul_Ti,P_numb_Ti)# Material matrix Ti
D_CuCr_strain= cfc.hooke(2,E_modul_CuCr,P_numb_CuCr)# Material matrix CuCr

print(D_CuCr_strain)
ep=[2,1]#[Ptype (plain-strain), thickness], needed in plante 

def plot_boundary_normals(coord, boundary_elements):
    plt.figure()
    
    for marker, elements in boundary_elements.items():
        if marker == MARKER_P0:
            for be in elements: ## loop over the P_0 boundary 
                
                n1, n2 = be['node-number-list']
                x1, y1 = coord[n1 - 1]
                x2, y2 = coord[n2 - 1]
        
                #midpoint of the boundary element 
                xm, ym = (x1 + x2) / 2, (y1 + y2) / 2
                
                # Tangential vector
                tx, ty = x2 - x1, y2 - y1
                length = np.sqrt(tx**2 + ty**2)
                tx, ty = tx / length, ty / length # Normalization
                
                # rotate normal vector 
                nx, ny = ty, -tx 
                
                # draw an arrow in the direction of the normals in the middle point
                plt.quiver(xm, ym, nx, ny, scale=12, color='red', width=0.004)

    plt.plot(coord[:,0], coord[:,1], 'k.', markersize=3)
    plt.axis('equal')
    plt.title("Surface normlas")
    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.grid(True)
    plt.show()

plot_boundary_normals(coord, boundary_elements)

# To construct the delta-temperature
a = T_0*np.ones((len(dofs),1))
a0=a
edof_temp=edof # save the edof for the temperature problem, construct a new edof below but need the temperature edof also

# implicit euler (again-this value can be taken above)
for i in range(6):
    f = np.matmul(C, a) + f_P_0*delta_time
    a,r = cfc.solveq(K_transient,f,bc,bc_value)
delta_temp =a-a0 # temperature difference between t=0 and t=60min, use to calculate thermal strain

# Calculate element-wise mean delta temperatures after one hour
element_temperatures = np.zeros(len(edof))
for i, ed in enumerate(edof):
    ed_np = np.array(ed) - 1 
    element_temperatures[i] = np.mean(delta_temp[ed_np]) 

# Generate new mesh for 2 DOFs per node
dofs_pn2 = 2 # displacement -> 2 dofs x,y
coord, edof, dofs, bdofs, bc, bc_value, element_markers, boundary_elements= generate_mesh(show_geometry=False, dofs_per_node=dofs_pn2)

# Essential boundary conditions
bc, bc_value = cfu.applybc(bdofs, bc, bc_value, MARKER_U0, U0, 0)

# New dimensions since mechanic problem has 2 DOFs per node
ex,ey = cfc.coordxtr (edof,coord,dofs)
K_strain = np.zeros((len(dofs)*2,len(dofs)*2))# Global stiffnes matrix. Factor 2 since dofs_pn = 2
f = np.zeros((len(dofs)*2, 1)) # Global force vector
thermal_strain= np.zeros((len(edof), 3)) # rows are 3 plain strain components for each element

# Calculate the boundary vector for the thermal strains and stiffness matrix
for i in range(len(edof)):

    if(element_markers[i]== Marker_Ti):

        alpha = alpha_exp_Ti
        thermal_strain[i] = [alpha*(E_modul_Ti/(1-P_numb_Ti)) * element_temperatures[i], alpha*(E_modul_Ti/(1-P_numb_Ti)) * element_temperatures[i], 0.0] # plain strain components for each element
        es = thermal_strain[i:i+1]  # gives 2D-shape (1, 3) needed in plantf
        f_elem = cfc.plantf(ex[i], ey[i], ep, es) # Internal element force vector for plain strain

        K_e_strain=cfc.plante(ex[i],ey[i],ep,D_Ti_strain,eq=None) # Element sitffness matrix
        K_strain,f = cfc.assem(edof[i],K_strain,K_e_strain,f, f_elem)
    
    else: # element_markers[i]== Marker_CuCr)
        alpha = alpha_exp_CuCr
        thermal_strain[i] = [alpha *(E_modul_CuCr/(1-P_numb_CuCr))* element_temperatures[i], alpha*(E_modul_CuCr/(1-P_numb_CuCr)) * element_temperatures[i], 0.0] # plain strain components for each element
        es = thermal_strain[i:i+1]  # gives 2D-shape (1, 3) needed in plantf
        f_elem = cfc.plantf(ex[i], ey[i], ep, es)# Internal element force vector for plain strain

        K_e_strain=cfc.plante(ex[i],ey[i],ep,D_CuCr_strain, eq=None)
        K_strain, f = cfc.assem(edof[i],K_strain,K_e_strain, f, f_elem)

# Force vector for p0 boundary
f_P_0 = np.zeros((len(dofs)*2,1))# global traction force vector

#calculate the force vector at the boundary due to P0
for marker,elements in boundary_elements.items():
    for be in elements:
        n1,n2 = be['node-number-list']
        i, j = int(n1)-1, int(n2)-1  # node-based indexing
        x1, y1 = coord[i]
        x2, y2 = coord[j]
        dx=x2-x1
        dy=y2-y1
        normal= np.array([dy,-dx])
        normal_length=np.linalg.norm(normal)
        dofs_e =[2*i,2*i+1,2*j,2*j+1] # structure of components, dofs=2 per node
        
        if marker == MARKER_P0:
            qn= -P0*normal/normal_length # find the normal
            fe_local = (normal_length/ 2.0) * np.array([[1,0], [0,1],[1,0],[0,1]])@qn # cluclate the flux (by hand)
            fe_local=fe_local.reshape((4,1))
        
            for m in range (4):
                f_P_0[dofs_e[m]] += fe_local[m]

# solve the eq. with thermal strains(and with P0) and U=0
a,r =cfc.solveq(K_strain,f+f_P_0,bc,bc_value)
dis_thermal=cfc.extract_eldisp(edof,a)

# Plot the displacements
def plot_displacements_with_reference(coord, edof, a, dofs_per_node=2, el_type=2, title="Displacement due to temperature and pressure", magnfac=int):

    cfv.figure()

    # Draw original mesh
    cfv.draw_mesh(
        coords=coord,
        edof=edof,
        dofs_per_node=dofs_pn2,
        el_type=el_type,
        title=title + "",
        filled=False,
        color="gray"
    )
    # Draw deformed mesh
    cfv.draw_displacements(
        a,
        coord,
        edof,
        dofs_per_node=dofs_pn2,
        el_type=el_type,
        magnfac=magnfac
    )
    plt.xlabel("X [m]") 
    plt.ylabel("Y [m]")
    cfv.showAndWait()

plot_displacements_with_reference(coord, edof, a, dofs_per_node=2, el_type=el_type, magnfac=5)

# Von Mises stress
dis_exp=cfc.extract_eldisp(edof,a) # Extract element displacements
sig_vec= np.zeros((len(edof), 4))# four stress components in plain stress

# method to convert element to node stress, given in instructions
def elmToNode(eV: np.array, edof: np.array) -> np.array:
    """
    Skattar nodvärden från element-baserade värden genom medelvärdesbildning.

    Args:
        eV (np.array): Elementvärden (en vektor med ett värde per element)
        edof (np.array): Elementanslutningsmatris (t.ex. [ [1, 2, 3], [2, 3, 4], ... ])

    Returns:
        np.array: Nodbundna värden (ett genomsnitt per nod)
    """

    nnod: int = np.max(edof_temp)      # Totalt antal noder (baserat på maxnodnummer i edof)
    ne:int =0
    nV = np.zeros((nnod,))         # Initiera nodvärdesvektor
              # Räknare för hur många element som bidrar till varje nod

    for n in range(0,nnod):
        ne=0
        for e,eldof in enumerate(edof):
            if((n+1) in eldof):
                ne+=1
                nV[n]+=eV[e]
        nV[n]/=ne
    return nV

# Solve the stress components for each element and store in each row in sig_vec
for i in range(len(edof)):
    if(element_markers[i]== Marker_Ti):
       sig_vec[i,:]= cfc.plants(ex[i],ey[i],ep,D_Ti_strain,dis_exp[i,:])[0] 
    else:
        sig_vec[i,:]=cfc.plants(ex[i],ey[i],ep,D_CuCr_strain,dis_exp[i,:])[0]

von_mises = [] # vector with the values for the von misses stress for each node

for i in range(len(edof)):
    # Calc and append effective stress to von_mises
    von_mises.append(np.sqrt(np.power(sig_vec[i,0],2)+np.power(sig_vec[i,1],2)+np.power(sig_vec[i,2],2) 
                             - sig_vec[i,0]*sig_vec[i,1]-sig_vec[i,2]*sig_vec[i,1]-sig_vec[i,2]*sig_vec[i,0]+ 3*np.power(sig_vec[i,3],2) ) )

von_mises = np.array(von_mises)
nodal_vonMises_stress =elmToNode(von_mises,edof_temp)## use the edof_temp due to dimensions (1 dof for effective stress)

# Plot nodal stress
cfv.figure()
cfv.draw_nodal_values(
    nodal_vonMises_stress,
    coord,
    edof_temp,
    levels =12,
    title="Von Mises – Effective Stress after 60 min",
    dofs_per_node=dofs_pn,
    el_type=el_type,
    draw_elements=False,
   
)
plt.xlabel("X [m]") 
plt.ylabel("Y [m]")
cfv.colorbar() 
cfv.showAndWait()

# Identify nodes belonging to each material
ti_nodes = set()
cucr_nodes = set()

for i, ed in enumerate(edof_temp):
    if element_markers[i] == Marker_Ti:
        ti_nodes.update(ed)
    elif element_markers[i] == Marker_CuCr:
        cucr_nodes.update(ed)

# Convert to zero-based indexing
ti_nodes = [n - 1 for n in ti_nodes]
cucr_nodes = [n - 1 for n in cucr_nodes]

# Find max von Mises stress per material
max_von_mises_ti = np.max(nodal_vonMises_stress[ti_nodes])
max_von_mises_cucr = np.max(nodal_vonMises_stress[cucr_nodes])
print(f"Max von Mises stress in Ti:    {max_von_mises_ti:.2f} Pa")
print(f"Max von Mises stress in CuCr:  {max_von_mises_cucr:.2f} Pa")
