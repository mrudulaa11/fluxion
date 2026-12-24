# Gray-Scott reaction-diffusion: two chemicals that grow spots, mazes and worms
param Du = 0.2097
param Dv = 0.105
param F  = 0.029 in [0.01, 0.08]
param k  = 0.057 in [0.04, 0.07]
domain x in [0, 128] n = 128
domain y in [0, 128] n = 128
u_t = Du*lap(u) - u*v^2 + F*(1 - u)
v_t = Dv*lap(v) + u*v^2 - (F + k)*v
init u = 1 - 0.5*step(x-56)*step(72-x)*step(y-56)*step(72-y)
init v = 0.25*step(x-56)*step(72-x)*step(y-56)*step(72-y) + 0.02*noise
bc u periodic
bc v periodic
run t in [0, 20000] dt = 1
