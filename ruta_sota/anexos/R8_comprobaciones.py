from math import comb, sqrt
def fisher2(a,n1,b,n2):
    K=a+b; N=n1+n2
    p=lambda x: comb(n1,x)*comb(n2,K-x)/comb(N,K)
    p0=p(a)
    return sum(p(x) for x in range(max(0,K-n2),min(K,n1)+1) if p(x)<=p0*(1+1e-12))
print("Fisher bilateral k/48 frente a 0/48:")
for k in (3,4,5,6,8):
    print(f"  {k}/48: p={fisher2(k,48,0,48):.5f}")
print("Fisher bilateral k/48 frente a 20/48 (own=1 a D=2):")
for k in (28,30,32):
    print(f"  {k}/48: p={fisher2(k,48,20,48):.5f}")
# slippi-ai: discount_from_halflife(halflife/FS) con frame_skip=1 por defecto
for hl,FS in ((8,3),(4,3)):
    step=0.5**(1/(hl/FS*60))
    print(f"halflife={hl}s FS={FS}: gamma_paso={step:.6f}  gamma_frame_equiv={step**(1/FS):.6f}  0.5^(1/(hl*60))={0.5**(1/(hl*60)):.6f}")
# melee-llm farm/rl.py gamma
print("melee-llm gamma por frame (8 s):", 2**(-1/(60*8)))
# Peso del descuento durante la demora: fraccion de credito perdida por no desplazar ventajas D frames
for D in (2,4,6,10,12,18):
    print(f"D={D}: gamma^D={(2**(-1/(480)))**D:.4f}")
# coste: frames necesarios para 1000 pasos E32 y horas a distintos throughputs
frames=131e6
for fps in (1850,6337,15025,28898,55000,70000):
    print(f"131M frames a {fps} f/s = {frames/fps/3600:.1f} h")
