import sys
import numpy as np

d = sys.argv[1]
X = np.load(d + "/NACA_Cylinder_X.npy", mmap_mode="r")
Y = np.load(d + "/NACA_Cylinder_Y.npy", mmap_mode="r")
Q = np.load(d + "/NACA_Cylinder_Q.npy", mmap_mode="r")
print("X", X.shape, "Y", Y.shape, "Q", Q.shape, "Qdtype", Q.dtype)

# какой срез = поверхность профиля: у airfoil маленький bbox (хорда ~[0,1]),
# у дальнего поля — большой.
x0 = np.asarray(X[0, :, 0]); y0 = np.asarray(Y[0, :, 0])
xl = np.asarray(X[0, :, -1]); yl = np.asarray(Y[0, :, -1])
print("radial=0  bbox: x[%.3f,%.3f] y[%.3f,%.3f]" % (x0.min(), x0.max(), y0.min(), y0.max()))
print("radial=-1 bbox: x[%.1f,%.1f] y[%.1f,%.1f]" % (xl.min(), xl.max(), yl.min(), yl.max()))
print("замкнут ли контур radial=0 (первая≈последняя точка)?",
      "d=%.4f" % float(np.hypot(x0[0]-x0[-1], y0[0]-y0[-1])))
# поле: Q[:,4] у Geo-FNO. Смотрим форму Q, чтобы понять ось компонент.
print("Q[0] ndim", Q[0].ndim, "| если (C,221,51): C=", Q.shape[1] if Q.ndim == 4 else "n/a")
