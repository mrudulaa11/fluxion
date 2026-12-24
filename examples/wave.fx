# 1D wave equation, second order in time (reduced automatically)
param c = 1
domain x in [0, 1] n = 200
u_tt = c^2 * u_xx
init u = exp(-200*(x-0.5)^2)
init u_t = 0
bc u dirichlet(0)
run t in [0, 2] dt = 0.002
