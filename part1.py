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
el_sizef = 0.05 # size of elements
el_type = 2 # triangular elements
dofs_pn = 1 # degrees of freedom = 1, temperature

#Boundary markers
MARKER_Q_in=1
MARKER_Q_ut=2
MARKER_Convetion=3
Marker_Ti=4
Marker_CuCr=5

# Values from instruction, opposite sign to instruction because of defined geometry and normals
Q_in = 5000 # Heat supply flux   
Q_ut = -1000 # Cooling heat flux
alpha_conv = 50 # Newton convection const.
T_inf = 293 # Ambient temp

def generate_mesh(show_geometry: bool):
    # initialize mesh
    g = cfg.geometry()
    P5 = 1.4+np.sqrt(0.05) # Calculate the position of point 5 (see plot)
    P11 = 3.5-1.7*np.sqrt(1-(0.5*0.5/(1.1*1.1)))# Calculate the position of point 11 (see plot)

    # add points
    g.point([0, 0], 0)
    g.point([0.7, 0], 1)
    g.point([0.7, 0.3], 2)
    g.point([1.4, 0.3], 3)
    g.point([1.4, 0], 4) # Centerpoint for the small circle
    g.point([P5, 0.2], 5)
    g.point([2, 0.2], 6)
    g.point([3.5, 0], 7) # Centerpoint for the ellipses
    g.point([2.5,0],8) # arbitrary point at the longest axle of the ellipses i.e. x-axis
    g.point([3.5, 0.9], 9)
    g.point([3.5, 1.1], 10)
    g.point([P11, 0.5], 11)
    g.point([1.4,0.5],12)
    g.point([0, 0.5], 13)
    
    # define lines / circle / ellips segments
    g.spline([0, 1], 1, ) # "Inside" of the body while symetric, no boundary condition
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
    g.spline([3,12],12) # line between the two materials, no boundary condition
   
    # define surface, the diffrent materials of the body
    g.surface([1, 2, 3,12,10,11], marker=Marker_Ti) 
    g.surface([4, 5, 6,7,8,9,12],marker=Marker_CuCr)

    # Draw the geometry and markers
    fig, ax = plt.subplots()
    cfv.draw_geometry(
        g,
        axes=ax,
        draw_points=True,
        label_points=True,
        label_curves=True,
        title=None,  
        font_size=11,
        N=20
    )

    # Add titel and axis
    ax.set_title("Geometry with markers", fontsize=14)
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")

    # adjust the title and axis
    plt.axis("equal")
    plt.grid(True)
    plt.show()

    # generate mesh
    mesh = cfm.GmshMesh(g)
    mesh.el_size_factor = el_sizef
    mesh.el_type = el_type
    mesh.dofs_per_node = dofs_pn
    mesh.return_boundary_elements = True # Returns elements that are a part of the global boundary
    coords, edof, dofs, bdofs, element_markers,boundary_elements  = mesh.create()

    # Draw the mesh
    cfv.figure()
    cfv.drawMesh(
    coords=coords,
    edof=edof,
    dofs_per_node=dofs_pn,
    el_type=el_type,
    filled=True,
    title="Mesh Grid with drawMesh from calfem.vis_mpl"
        )
    
    # Titel on axis for mesh
    plt.xlabel("X [m]") 
    plt.ylabel("Y [m]")
    cfv.showAndWait()
   
    # Boundary Conditions - empty beacuse no Dirichlet
    bc, bc_value = np.array([], 'i'), np.array([], 'f') 

    # return
    return (coords, edof, dofs, bdofs, bc, bc_value, element_markers, boundary_elements)

coord, edof, dofs, bdofs, bc, bc_value, element_markers, boundary_elements= generate_mesh(show_geometry=True)

f_boundary_flux = np.zeros((len(dofs),1)) # Global f-vector for the boundary conditions related to heat flux
K_c = np.zeros((len(dofs), len(dofs)))# # Global boundary convection matrix 
# no load vector is used

for marker,elements in boundary_elements.items(): # gives the dictionary of markers as keys and elements as values of the boundary of the mesh-as tuples
    for be in elements: ## Loop over elements on the boundary
        n1,n2 = be['node-number-list'] # Dictonary wiht key -node-number-list - which unpack the values
        i, j = int(n1)-1, int(n2)-1  # zero-based indexing in pyhton
        x1, y1 = coord[i]
        x2, y2 = coord[j]
        deltaL = np.sqrt((x2 - x1)**2 + (y2 - y1)**2) # Calculate the length of the element boundary
        dofs_e =[i,j] # Degress of freedom for the element

        if marker == MARKER_Q_in:
            # Local force vector for essential boundary condition (Calculated by hand)
            fb_local = Q_in * deltaL / 2.0 * np.array([[1], [1]])

            for m in range (2):  # Assembly of global boundary force vector with respect to the dofs_e (2)
                f_boundary_flux[dofs_e[m]] += fb_local[m]

        if marker == MARKER_Q_ut:
             # Local force vector for essential boundary condition (Calculated by hand)
            fb_local = Q_ut * deltaL / 2.0 * np.array([[1], [1]])

            for m in range (2): # Assembly of global boundary force vector with respect to the dofs_e (2)
                f_boundary_flux[dofs_e[m]] += fb_local[m]

        if marker == MARKER_Convetion:
            # Local force vector and matrix for convection boundary condition (Calculated by hand)
            fb_local = T_inf * alpha_conv * deltaL / 2 * np.array([[1], [1]])
            Kc_local = alpha_conv * deltaL / 6 * np.array([[2, 1], [1, 2]])

             # Assembly of global boundary force vector and convection matrix
            for m in range (2):
                f_boundary_flux[dofs_e[m]] += fb_local[m]
                for n in range (2):
                    K_c[dofs_e[m],dofs_e[n]] += Kc_local[m,n]

# Assemble of the stiffness matrix
K = np.zeros((len(dofs),len(dofs))) # Global stifness matrix for the thermal problem 
ex,ey = cfc.coordxtr (edof,coord,dofs) # Global element coordinate vectors
t=[1] ## thickness
D_Ti = 12*np.eye(2) # Constitutive conductivity matrix titanium (isotropy)
D_CuCr= 323*np.eye(2) # Constitutive conductivity matrix CuCr (isotropy)

for i in range(len(edof)):

    if(element_markers[i]== Marker_Ti):
        Ke = cfc.flw2te(ex[i],ey[i],t, D_Ti) # Element stiffness matrix
        K = cfc.assem(edof[i],K,Ke) # Assemble in to the global stiffness matrix
    
    else: # element_markers[i]== Marker_CuCr)
        Ke = cfc.flw2te(ex[i],ey[i],t, D_CuCr) # Element stiffness matrix
        K = cfc.assem(edof[i],K,Ke) # Assemble in to the global stiffness matrix


K = K+K_c # Including the convection matrix to the solution
a,r = cfc.solveq(K,f_boundary_flux, bc, bc_value) # Solving the equation and returns the nodal temperatures!

# Calculate the average temperatures in an element from nodal temperatures
element_temperatures = np.zeros(len(edof))
for i, ed in enumerate(edof):
    element_temperatures[i] = np.mean(a[ed - 1])  # zeroe-based indexing



#Plot nodal temperatures
cfv.figure()
cfv.draw_nodal_values(
    a, # nodal temperatures
    coord,
    edof,
    levels =12,
    title="Stationary temperature distribution",
    dofs_per_node=dofs_pn,
    el_type=el_type,
    draw_elements=False,
   
)
plt.xlabel("X [m]")  
plt.ylabel("Y [m]")
cfv.colorbar() 
cfv.showAndWait()



# Plot element temperatures
cfv.figure()
cfv.draw_element_values(
    element_temperatures, # element temperatures
    coord,
    edof,
    dofs_per_node=dofs_pn,
    el_type=el_type,
    title="Stationary temperature distribution"
)
plt.xlabel("X [m]") 
plt.ylabel("Y [m]")
cfv.colorbar()
cfv.showAndWait()

print(np.max(a))
print(np.min(a))