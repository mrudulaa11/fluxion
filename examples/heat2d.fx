# 2D heat equation on the unit square. Exact: exp(-2*alpha*pi^2*t) * sin(pi*x)*sin(pi*y)
param alpha = 0.1
domain x in [0, 1] n = 64
domain y in [0, 1] n = 64
u_t = alpha*(u_xx + u_yy)
init u = sin(pi*x)*sin(pi*y)
bc u dirichlet(0)
run t in [0, 0.5] dt = 0.0002
