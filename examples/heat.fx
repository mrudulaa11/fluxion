# 1D heat equation with fixed ends. Exact: exp(-alpha*pi^2*t) * sin(pi*x)
param alpha = 0.1 in [0.01, 1]
domain x in [0, 1] n = 200
u_t = alpha * u_xx
init u = sin(pi*x)
bc u dirichlet(0)
run t in [0, 2] dt = 0.0001
