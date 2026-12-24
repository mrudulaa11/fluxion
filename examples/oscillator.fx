# Harmonic oscillator, second order: x(t) = cos(t)
# Fluxion rewrites it as  x' = x_t,  x_t' = -x
x'' = -x
init x = 1
init x' = 0
run t in [0, 20] dt = 0.01
