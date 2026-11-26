"""Modelo físico extraído del notebook académico NOTEBOOKFINAL_Actualizado(2)."""

import numpy as np


# Tabla 5, página 6, DOI 10.5281/zenodo.11372221.
FDC = np.arange(10, 101, 10, dtype=float)
U_DATOS = FDC/100
T_DATOS = np.array([66.70,61.95,52.41,48.31,45.68,43.80,42.88,41.49,40.92,40.27])
P_DATOS = np.array([215.30,214.32,212.34,209.29,210.41,215.44,216.76,222.51,229.42,236.90])
P_AUTOR = np.array([214.441,211.703,202.620,198.595,197.401,198.692,203.418,209.301,219.114,231.495])
ENTRENA = np.array([0,2,4,6,8,9])
RESERVA = np.array([1,3,5,7])

def ajustar_datos(T_aire_referencia=25.0):
    """Ajusta con seis filas. La temperatura de aire es un SUPUESTO."""
    if T_aire_referencia >= np.min(T_DATOS):
        raise ValueError('El aire de referencia debe ser menor que las temperaturas medidas.')
    b = 2*25.2  # Dos ventiladores de 25.2 W; sección 3.1.1.
    P_sin_fan = P_DATOS-b*U_DATOS**3  # Inferencia, no medición separada.
    X = np.column_stack([np.ones(len(ENTRENA)), T_DATOS[ENTRENA]])
    a, alpha = np.linalg.lstsq(X,P_sin_fan[ENTRENA],rcond=None)[0]
    H_estimado = P_DATOS/(T_DATOS-T_aire_referencia)
    X_h = np.column_stack([np.ones(len(ENTRENA)), U_DATOS[ENTRENA]])
    h0,k = np.linalg.lstsq(X_h,H_estimado[ENTRENA],rcond=None)[0]
    return dict(a=float(a), alpha=float(alpha), h0=float(h0), k=float(k), b=b,
                T_aire_referencia=T_aire_referencia)

def parametros_base():
    f=ajustar_datos()
    return dict(P_ref=f['a']+f['alpha']*50, T_ref=50.0, alpha=f['alpha'],
                h0=f['h0'], k=f['k'], b=f['b'], T_a=25.0,
                G=800.0, Q_max=12000.0, COP=3.0, C_s=800.0, C_r=200000.0,
                u_min=0.1, u_max=1.0, T_min_modelo=float(T_DATOS.min()),
                T_max=65.0, T_max_modelo=float(T_DATOS.max()), N_documentados=32)

def validar(N,u,p):
    if not np.isfinite(N) or int(N)!=N or N<1:
        raise ValueError('N debe ser entero positivo.')
    if not np.isfinite(u) or not p['u_min']<=u<=p['u_max']:
        raise ValueError('Ventilación fuera del intervalo calibrado [0.1,1].')
    if not all(np.isfinite(v) for v in p.values()):
        raise ValueError('Los parámetros deben ser finitos.')
    for k in ['h0','k','b','G','Q_max','COP','C_s','C_r']:
        if p[k]<=0: raise ValueError(k+' debe ser positivo.')
    if p['alpha']<0 or not p['T_min_modelo']<p['T_max']<=p['T_max_modelo']:
        raise ValueError('Revisar alpha o límites térmicos.')
    if p['P_ref']+p['alpha']*(p['T_min_modelo']-p['T_ref'])<=0:
        raise ValueError('Potencia no positiva en el intervalo de modelado.')

def potencia_fan(u,p):
    """Potencia de los dos ventiladores DE CADA servidor [W]."""
    return p['b']*np.asarray(u)**3

def potencia_servidor(T,u,p):
    """Potencia por servidor, incluidos sus ventiladores [W]."""
    return p['P_ref']+p['alpha']*(np.asarray(T)-p['T_ref'])+potencia_fan(u,p)

def transferencia(u,p):
    """Conductancia efectiva por servidor [W/K]."""
    return p['h0']+p['k']*np.asarray(u)

def temperatura_ensayo(u,p):
    """Predicción del servidor aislado con aire del ensayo supuesto a 25 °C."""
    h=transferencia(u,p)
    a=p['P_ref']-p['alpha']*p['T_ref']
    return (h*25+a+potencia_fan(u,p))/(h-p['alpha'])

def matriz_lineal(N,u,p):
    """Matriz A y vector c de dx/dt=A*x+c, sin saturación externa."""
    validar(N,u,p)
    h=transferencia(u,p); alpha=p['alpha']
    a=p['P_ref']-alpha*p['T_ref']
    A=np.array([[(alpha-h)/p['C_s'],h/p['C_s']],
                [N*h/p['C_r'],-(N*h+p['G'])/p['C_r']]])
    c=np.array([(a+potencia_fan(u,p))/p['C_s'],p['G']*p['T_a']/p['C_r']])
    return A,c

def equilibrio(N,u,p):
    """Equilibrio físico no saturado y evaluación de restricciones."""
    validar(N,u,p)
    h=transferencia(u,p)
    R=1/h+N/p['G']
    d=1-p['alpha']*R
    if d<=0:
        return dict(estable=False,viable=False,motivo='realimentación térmica',d=d)
    base=p['P_ref']+p['alpha']*(p['T_a']-p['T_ref'])
    ps=(base+potencia_fan(u,p))/d
    Ts=p['T_a']+R*ps; Tr=p['T_a']+N*ps/p['G']
    Q=N*ps
    capacidad=Q<p['Q_max']-1e-7
    rango=p['T_min_modelo']-1e-7<=Ts<=p['T_max_modelo']+1e-7
    temperatura=Ts<=p['T_max']+1e-7
    viable=bool(capacidad and rango and temperatura)
    motivo='viable' if viable else ('capacidad compartida' if not capacidad else
           'rango de calibración' if not rango else 'temperatura operativa')
    return dict(estable=bool(capacidad),viable=viable,motivo=motivo,d=d,
                T_s=Ts,T_r=Tr,P_servidor=ps,Q=Q,
                P_fan_total=N*potencia_fan(u,p),P_externa=Q/p['COP'],
                P_total=Q*(1+1/p['COP']))

def rhs(x,N,u,p):
    """Balance servidor y sala. Incluye saturación de refrigeración [K/s]."""
    Ts,Tr=x
    q=transferencia(u,p)*(Ts-Tr)
    q_ext=min(p['G']*(Tr-p['T_a']),p['Q_max'])
    return np.array([(potencia_servidor(Ts,u,p)-q)/p['C_s'],
                     (N*q-q_ext)/p['C_r']])

def solucion_exacta(t,x0,N,u,p):
    """Solución matricial analítica SIN saturación; no integra en el tiempo."""
    A,c=matriz_lineal(N,u,p)
    eq=-np.linalg.solve(A,c)
    lam,V=np.linalg.eig(A)
    t=np.atleast_1d(np.asarray(t,dtype=float))
    pesos=np.linalg.solve(V,np.asarray(x0)-eq)
    exp=np.exp(t[:,None]*lam[None,:])
    return np.real_if_close(eq+(exp*pesos)@V.T).real

def simular(N,u,x0,dt,t_total,p):
    """Euler propio. Detiene al salir del intervalo de calibración."""
    validar(N,u,p)
    x0=np.asarray(x0,dtype=float)
    if x0.shape!=(2,) or not np.all(np.isfinite(x0)):
        raise ValueError('x0 debe contener [T_servidor,T_sala].')
    if not p['T_min_modelo']<=x0[0]<=p['T_max_modelo'] or x0[1]<p['T_a']:
        raise ValueError('Estado inicial fuera del alcance declarado.')
    if not np.isfinite(dt) or not np.isfinite(t_total) or dt<=0 or t_total<=0:
        raise ValueError('Los tiempos deben ser positivos y finitos.')
    A,_=matriz_lineal(N,u,p); lam=np.linalg.eigvals(A)
    paso_maximo = min(dt, t_total)
    if np.all(np.real(lam) < 0) and np.any(np.abs(1 + paso_maximo * lam) >= 1):
        raise ValueError('Paso inestable para Euler en el régimen no saturado.')
    pasos=int(np.ceil(t_total/dt))
    if pasos>2_000_000: raise ValueError('Demasiados pasos.')
    t=np.zeros(pasos+1); X=np.zeros((pasos+1,2)); X[0]=x0
    estado='tiempo_completo';ultimo=0
    for n in range(pasos):
        paso=min(dt,t_total-t[n])
        nuevo=X[n]+paso*rhs(X[n],N,u,p)
        if not np.all(np.isfinite(nuevo)): raise FloatingPointError('Estado no finito.')
        fraccion=1.0
        if nuevo[0]>p['T_max_modelo']:
            fraccion=(p['T_max_modelo']-X[n,0])/(nuevo[0]-X[n,0])
            estado='limite_superior_modelo'
        elif nuevo[0]<p['T_min_modelo']:
            fraccion=(p['T_min_modelo']-X[n,0])/(nuevo[0]-X[n,0])
            estado='limite_inferior_modelo'
        t[n+1]=t[n]+paso*fraccion
        X[n+1]=X[n]+fraccion*(nuevo-X[n]);ultimo=n+1
        if estado!='tiempo_completo':break
    t=t[:ultimo+1];X=X[:ultimo+1]
    P_rack=N*potencia_servidor(X[:,0],u,p)
    Q_ext=np.minimum(p['G']*(X[:,1]-p['T_a']),p['Q_max'])
    P_ext=np.maximum(Q_ext,0)/p['COP']
    P_total=P_rack+P_ext
    E=np.r_[0,np.cumsum(P_total[:-1]*np.diff(t))]
    return dict(t=t,X=X,P_rack=P_rack,Q_ext=Q_ext,P_ext=P_ext,
                P_total=P_total,E=E,estado=estado)

def optimizar_malla(N, p, puntos=2001):
    controles = np.linspace(p['u_min'], p['u_max'], puntos)
    mejor = None
    for u in controles:
        resultado = equilibrio(N, float(u), p)
        if resultado['viable']:
            if mejor is None or resultado['P_total'] < mejor['P_total']:
                mejor = dict(resultado, N=N, u=float(u))
    return mejor

def primer_cruce(simulacion, umbral):
    temperaturas = simulacion['X'][:, 0]
    tiempos = simulacion['t']
    indices = np.flatnonzero(temperaturas >= umbral)
    if not len(indices):
        return None
    j = indices[0]
    if j == 0:
        return float(tiempos[0])
    return float(np.interp(umbral, temperaturas[j-1:j+1], tiempos[j-1:j+1]))

def proyectar(servidores_inicio=32, servidores_despues=55,
              refrigeracion_kw=12.0, limite_cpu_c=65.0,
              paso_s=1.0, duracion_min=60.0):
    # Q_max representa la capacidad térmica; el código interno usa watts.
    parametros = parametros_base()
    parametros['Q_max'] = 1000 * refrigeracion_kw
    parametros['T_max'] = limite_cpu_c

    # Buscamos el punto de menor consumo ANTES de encender más servidores.
    inicio = optimizar_malla(servidores_inicio, parametros)
    if inicio is None:
        raise ValueError('No hay un equilibrio inicial viable. Prueba con menos '
                         'servidores al inicio o revisa la refrigeración y el límite de CPU.')

    # Después del salto mantenemos fija la ventilación inicial.
    ventilacion = inicio['u']
    temperaturas_iniciales = [inicio['T_s'], inicio['T_r']]
    resultado = simular(servidores_despues, ventilacion, temperaturas_iniciales,
                        paso_s, 60 * duracion_min, parametros)
    cruce_s = primer_cruce(resultado, limite_cpu_c)

    return {
        'minutos': resultado['t'] / 60,
        'cpu_c': resultado['X'][:, 0],
        'aire_c': resultado['X'][:, 1],
        'potencia_kw': resultado['P_total'] / 1000,
        'cruce_min': None if cruce_s is None else cruce_s / 60,
        'inicio': inicio,
        'estado': resultado['estado'],
    }

