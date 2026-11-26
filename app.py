import time
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from modelo import proyectar

st.set_page_config(page_title='Simulador térmico | Empa NEST', page_icon='🌡️', layout='wide')
st.title('¿Cuántos servidores podemos refrigerar?')
st.caption('Física A · Universidad de los Andes · Modelo del piloto Empa NEST')
st.write('Cambia la cantidad de servidores y observa cómo evoluciona la temperatura de la CPU con el método de Euler.')
st.markdown('**1 segundo real ≈ 1 minuto simulado.** La integración conserva su propio paso de Euler.')

with st.sidebar:
    st.header('Parámetros')
    with st.form('controles'):
        n0 = st.number_input('Servidores iniciales', 1, 200, 32, 1)
        n1 = st.number_input('Servidores después (principal)', 1, 200, 55, 1)
        nc = st.number_input('Servidores de comparación (0 = ninguno)', 0, 200, 54, 1)
        refs = st.text_input('Referencias (separadas por coma)', '32, 40, 45, 50')
        kw = st.number_input('Refrigeración térmica (kW)', 0.1, 100.0, 12.0, 0.1)
        limite = st.number_input('Límite CPU (°C)', 40.3, 66.7, 65.0, 0.1)
        dt = st.number_input('Paso de Euler (s)', 0.1, 30.0, 1.0, 0.1)
        dur = st.number_input('Duración simulada (min)', 1, 180, 60, 1)
        iniciar = st.form_submit_button('Iniciar / repetir', type='primary', use_container_width=True)
    st.caption('La ventilación se optimiza para el estado inicial y se mantiene fija tras el salto de carga.')
    st.markdown('[Consultar notebook académico](https://colab.research.google.com/drive/19Aes4S1HVe8lLYWWk9JDbhtxD78dXU17?usp=sharing)')

if 'prueba' not in st.session_state:
    st.session_state.prueba = None

if iniciar:
    try:
        referencias = [int(x.strip()) for x in refs.split(',') if x.strip()]
        cantidades = list(dict.fromkeys([n1] + ([nc] if nc else []) + referencias))
        if len(cantidades) > 10 or any(n < 1 or n > 200 for n in cantidades):
            raise ValueError('Usa máximo diez curvas y cantidades entre 1 y 200.')
        if len(cantidades)*dur*60/dt > 500_000:
            raise ValueError('Reduce la duración o cantidad de curvas, o aumenta el paso de Euler.')
        with st.spinner('Calculando trayectorias de Euler…'):
            resultados = {n: proyectar(n0, n, kw, limite, dt, dur) for n in cantidades}
        principal = resultados[n1]
        cruce = principal['cruce_min']
        fin = float(cruce if cruce is not None else principal['minutos'][-1])
        st.session_state.prueba = dict(resultados=resultados, n0=n0, n1=n1,
            limite=limite, dur=dur, fin=fin, inicio=time.monotonic(),
            tiempo=0., estado='corriendo')
    except (ValueError, FloatingPointError, OverflowError) as exc:
        st.session_state.prueba = None
        st.error(str(exc))

COLORES = {32:'#64748b', 40:'#527fa6', 45:'#76649b', 50:'#b58a36', 54:'#006b68', 55:'#a44124'}
OTROS = ['#2563eb','#9333ea','#15803d','#c2410c','#0891b2','#be185d']

def tiempo_texto(minutos):
    m, s = divmod(round(float(minutos)*60), 60)
    return f'{m} min {s:02d} s'

def tramo(r, hasta, limite):
    t, y = r['minutos'], r['cpu_c']
    cruce = r['cruce_min']
    fin = min(hasta, float(t[-1]), cruce if cruce is not None else float(t[-1]))
    # Reducir sólo los puntos que se envían a la gráfica, no los pasos de Euler.
    muestras = np.linspace(0, fin, max(2, min(800, int(fin*12)+1)))
    valores = np.interp(muestras, t, y)
    if cruce is not None and fin >= cruce:
        valores[-1] = limite
    return muestras, valores

@st.fragment(run_every='1s' if st.session_state.prueba and st.session_state.prueba['estado']=='corriendo' else None)
def animacion():
    p = st.session_state.prueba
    if p is None:
        st.info('Configura los parámetros en el panel lateral y pulsa Iniciar / repetir.')
        return
    if p['estado'] == 'corriendo':
        p['tiempo'] = min(p['fin'], time.monotonic()-p['inicio'])
        if p['tiempo'] >= p['fin']:
            p['estado'] = 'finalizado'
            st.rerun()
    a, b, c = st.columns(3)
    if a.button('Detener', disabled=p['estado']!='corriendo', use_container_width=True):
        p['estado'] = 'pausado'
        st.rerun()
    if b.button('Continuar', disabled=p['estado']!='pausado', use_container_width=True):
        p['inicio'] = time.monotonic()-p['tiempo']
        p['estado'] = 'corriendo'
        st.rerun()
    if c.button('Reiniciar', use_container_width=True):
        p['inicio'] = time.monotonic()
        p['tiempo'] = 0.
        p['estado'] = 'corriendo'
        st.rerun()
    r = p['resultados'][p['n1']]
    t = p['tiempo']
    cpu = float(np.interp(t, r['minutos'], r['cpu_c']))
    aire = float(np.interp(t, r['minutos'], r['aire_c']))
    alarma = r['cruce_min'] is not None and t >= r['cruce_min']
    if alarma:
        cpu = p['limite']
        st.markdown('''<style>@keyframes alerta{0%,100%{background:#991b1b}50%{background:#dc2626}} .alerta-empa{animation:alerta 1.6s infinite;color:white;padding:16px;border-radius:10px;font-weight:bold;} @media(prefers-reduced-motion:reduce){.alerta-empa{animation:none;background:#991b1b}}</style>''', unsafe_allow_html=True)
        st.markdown(f'<div class="alerta-empa">⚠ Límite térmico alcanzado: {cpu:.2f} °C · Simulación detenida en {tiempo_texto(t)}</div>', unsafe_allow_html=True)
    elif p['estado']=='finalizado':
        if r['estado'] == 'tiempo_completo':
            st.success('Duración completada sin alcanzar el límite térmico.')
        else:
            st.warning('Simulación detenida: salida del intervalo de calibración.')
    elif p['estado']=='pausado':
        st.info('Simulación pausada.')
    else:
        st.info('Simulación en curso…')
    cols = st.columns(4)
    cols[0].metric('CPU principal', f'{cpu:.2f} °C')
    cols[1].metric('Aire de la sala', f'{aire:.2f} °C')
    cols[2].metric('Tiempo simulado', tiempo_texto(t))
    cols[3].metric('Ventilación fija', f"{r['inicio']['u']:.1%}")
    fig = go.Figure()
    for i,(n, resultado) in enumerate(sorted(p['resultados'].items())):
        x,y = tramo(resultado, t, p['limite'])
        llego = resultado['cruce_min'] is not None and t >= resultado['cruce_min']
        color = '#dc2626' if llego and n==p['n1'] else COLORES.get(n, OTROS[i%len(OTROS)])
        fig.add_trace(go.Scatter(x=x,y=y,mode='lines',name=f'{n} servidores'+(' (principal)' if n==p['n1'] else ''),line=dict(color=color,width=3.5 if n==p['n1'] else 2),hovertemplate='%{x:.2f} min · %{y:.2f} °C<extra>%{fullData.name}</extra>'))
        if llego:
            fig.add_trace(go.Scatter(x=[x[-1]],y=[y[-1]],mode='markers',marker=dict(color=color,size=10),showlegend=False,hoverinfo='skip'))
    fig.add_hline(y=p['limite'],line_dash='dash',line_color='#dc2626',annotation_text='Límite operativo')
    inicial = r['inicio']['T_s']
    fig.update_layout(title='Evolución térmica de la CPU (Tₛ) mediante Euler',xaxis_title='Tiempo desde el salto (min)',yaxis_title='Temperatura CPU (°C)',xaxis=dict(range=[0,p['dur']]),yaxis=dict(range=[max(0,min(40.,inicial-2)),max(68.,p['limite']+1)]),legend=dict(orientation='h',y=-0.23),height=500,margin=dict(l=35,r=20,t=60,b=100),hovermode='x unified')
    st.plotly_chart(fig,use_container_width=True,config={'displayModeBar':False})
    st.caption('Las curvas secundarias se recortan en su propio límite. Toda la animación se detiene cuando el escenario principal alcanza el suyo.')

animacion()
with st.expander('Sobre el modelo y sus límites'):
    st.write('El piloto documenta 32 servidores y 12 kW de capacidad térmica. El modelo calcula dos temperaturas acopladas, servidor y aire, con saturación de la refrigeración. Los escenarios de mayor carga y el umbral operativo de 65 °C son supuestos de simulación, no mediciones de Empa. Las capacidades térmicas adoptadas afectan los tiempos estimados. No es una herramienta de operación real.')
    st.markdown('[Piloto ECO-Qube](https://ecoqube.org/news/ecoqube-dc-pilot-empa/) · [Datos de servidores OCP](https://zenodo.org/records/11372221)')
