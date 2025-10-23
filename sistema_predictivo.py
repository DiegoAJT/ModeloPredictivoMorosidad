import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart


st.set_page_config(page_title="Análisis de Riesgo", layout="wide", initial_sidebar_state="expanded")

# BARRA DE NAVEGACIÓN
with st.sidebar:
    st.title("Navegación")
    st.markdown("---")
    
    # Selector de módulo
    modulo_seleccionado = st.radio(
        "Selecciona el módulo:",
        ["Módulo Principal", "Dashboard de Gestión", "Acciones de Comunicación"],
        index=0
    )
    
    st.markdown("---")
    st.info("**Sistema de Predicción de Morosidad**")

# Título principal
st.title("Sistema de Predicción de Riesgo de Morosidad")

# MÓDULO PRINCIPAL
if modulo_seleccionado == "Módulo Principal":
    
    uploaded_file = st.file_uploader("Subir archivo Excel", type=['xlsx', 'xls'])

    if uploaded_file is not None:
        leerExcel = pd.read_excel(uploaded_file)
        
        columnas_clave = [
            "PRECIO DE MINUTA",
            "CUOTA INICIAL ABONADA",
            "MONTO DESEMBOLSO (INCLUYE BONOS)",
            "MONTO DE AFP",
            "TIPO DE CREDITO",
            "BANCO",
            "CARTA FIANZA",
            "TIENE BONO MIVIVIENDA",
            "TIENE BONO VERDE (BBP)",
            "INMUEBLE",
            "INGRESOS DECLARADOS (POR MES)",
            "ANTIGUEDAD LABORAL (POR AÑO)",
            "NUMERO ABONOS PACTADOS",
            "CORREO"
        ]

        # Verificar columnas disponibles
        columnas_disponibles = [col for col in columnas_clave if col in leerExcel.columns]
        leerExcel = leerExcel[columnas_disponibles].copy()
        
        leerExcel["PORCENTAJE_CUOTA_INICIAL"] = leerExcel["CUOTA INICIAL ABONADA"] / leerExcel["PRECIO DE MINUTA"]
        leerExcel["RELACION_CUOTA_INGRESO"] = (leerExcel["PRECIO DE MINUTA"] * 0.007) / leerExcel["INGRESOS DECLARADOS (POR MES)"]

        codificador_banco = LabelEncoder()
        codificador_credito = LabelEncoder()
        codificador_inmueble = LabelEncoder()

        leerExcel["CODIGO_BANCO"] = codificador_banco.fit_transform(leerExcel["BANCO"].fillna("Sin Banco"))
        leerExcel["CODIGO_TIPO_CREDITO"] = codificador_credito.fit_transform(leerExcel["TIPO DE CREDITO"].fillna("Sin Credito"))
        leerExcel["CODIGO_INMUEBLE"] = codificador_inmueble.fit_transform(leerExcel["INMUEBLE"].fillna("Sin Inmueble"))

        leerExcel["TIENE_CARTA_FIANZA"] = leerExcel["CARTA FIANZA"].notna().astype(int)
        leerExcel["TIENE_BONO_MIVIVIENDA"] = (leerExcel["TIENE BONO MIVIVIENDA"] == "SI").astype(int)
        leerExcel["TIENE_BONO_VERDE"] = (leerExcel["TIENE BONO VERDE (BBP)"] == "SI").astype(int)

        leerExcel = leerExcel[
            (leerExcel["PRECIO DE MINUTA"] > 0) &
            (leerExcel["CUOTA INICIAL ABONADA"] > 0) &
            (leerExcel["PORCENTAJE_CUOTA_INICIAL"] <= 1) &
            (leerExcel["INGRESOS DECLARADOS (POR MES)"] > 0) &
            (leerExcel["ANTIGUEDAD LABORAL (POR AÑO)"] > 0) &
            (leerExcel["NUMERO ABONOS PACTADOS"] > 0)
        ].fillna(0)

        st.write(f"Clientes válidos: {len(leerExcel)}")

        conditions = [
            (leerExcel["PORCENTAJE_CUOTA_INICIAL"] >= 0.20) &
            (leerExcel["RELACION_CUOTA_INGRESO"] <= 0.35) &
            (leerExcel["ANTIGUEDAD LABORAL (POR AÑO)"] >= 3),

            (leerExcel["PORCENTAJE_CUOTA_INICIAL"] >= 0.10) &
            (leerExcel["RELACION_CUOTA_INGRESO"] <= 0.45)
        ]

        choices = ["🟩 BAJO", "🟨 MEDIO"]
        leerExcel["RIESGO"] = np.select(conditions, choices, default="🟥 ALTO")

        features = [
            "PORCENTAJE_CUOTA_INICIAL", "PRECIO DE MINUTA", "CUOTA INICIAL ABONADA",
            "MONTO DESEMBOLSO (INCLUYE BONOS)", "MONTO DE AFP", "CODIGO_BANCO",
            "CODIGO_TIPO_CREDITO", "TIENE_CARTA_FIANZA", "TIENE_BONO_MIVIVIENDA",
            "TIENE_BONO_VERDE", "CODIGO_INMUEBLE",
            "INGRESOS DECLARADOS (POR MES)", "ANTIGUEDAD LABORAL (POR AÑO)", "NUMERO ABONOS PACTADOS",
            "RELACION_CUOTA_INGRESO"
        ]

        X = leerExcel[features]
        y = leerExcel["RIESGO"]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        modelo_rf = RandomForestClassifier(n_estimators=100, random_state=42)
        modelo_rf.fit(X_train, y_train)

        precision = modelo_rf.score(X_test, y_test)
        st.write(f"Precisión del modelo: {precision:.1%}")

        leerExcel["RIESGO_PREDICHO"] = modelo_rf.predict(X)

        # Guardar en session state para el dashboard
        st.session_state.datos_procesados = leerExcel
        st.session_state.resultados = leerExcel[[
            "PRECIO DE MINUTA", "CUOTA INICIAL ABONADA", "PORCENTAJE_CUOTA_INICIAL",
            "INGRESOS DECLARADOS (POR MES)", "ANTIGUEDAD LABORAL (POR AÑO)", "NUMERO ABONOS PACTADOS",
            "BANCO", "TIPO DE CREDITO", "INMUEBLE", "RIESGO_PREDICHO", "CORREO"
        ]]

        st.subheader("RESUMEN DE RIESGO PREDICHO:")
        st.write(st.session_state.resultados["RIESGO_PREDICHO"].value_counts())
        
        st.subheader("MOSTRANDO 100 CLIENTES:")
        st.dataframe(st.session_state.resultados.head(100))

# DASHBOARD DE GESTIÓN
elif modulo_seleccionado == "Dashboard de Gestión":
    st.header("Dashboard de Gestión")
    
    if 'datos_procesados' not in st.session_state:
        st.warning("No hay datos analizados. Por favor, ejecuta primero el análisis en el Módulo Principal.")
    else:
        datos = st.session_state.datos_procesados
        resultados = st.session_state.resultados
        
        # Métricas principales
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            total = len(resultados)
            st.metric("Total Clientes", total)
        
        with col2:
            alto_riesgo = len(resultados[resultados["RIESGO_PREDICHO"] == "🟥 ALTO"])
            st.metric("Alto Riesgo", alto_riesgo)
        
        with col3:
            medio_riesgo = len(resultados[resultados["RIESGO_PREDICHO"] == "🟨 MEDIO"])
            st.metric("Medio Riesgo", medio_riesgo)
        
        with col4:
            bajo_riesgo = len(resultados[resultados["RIESGO_PREDICHO"] == "🟩 BAJO"])
            st.metric("Bajo Riesgo", bajo_riesgo)
        
        # Gráficos
        col1, col2 = st.columns(2)
        
        with col1:
            # Gráfico de distribución de riesgo
            fig, ax = plt.subplots(figsize=(8, 6))
            conteo_riesgos = resultados["RIESGO_PREDICHO"].value_counts()
            
            # Convertir índices a strings para evitar el error
            categorias = [str(x) for x in conteo_riesgos.index]
            valores = conteo_riesgos.values
            
            colores = {'🟥 ALTO': 'red', '🟨 MEDIO': 'orange', '🟩 BAJO': 'green'}
            colores_barras = [colores.get(riesgo, 'gray') for riesgo in conteo_riesgos.index]
            
            ax.bar(categorias, valores, color=colores_barras)
            ax.set_title('Distribución de Riesgo de Morosidad')
            ax.set_ylabel('Número de Clientes')
            plt.xticks(rotation=45)
            st.pyplot(fig)
        
        with col2:
            # Gráfico de relación cuota/ingreso por riesgo
            fig, ax = plt.subplots(figsize=(8, 6))
            
            # Datos para el gráfico
            riesgo_promedio = resultados.groupby("RIESGO_PREDICHO")["PORCENTAJE_CUOTA_INICIAL"].mean()
            categorias_riesgo = [str(x) for x in riesgo_promedio.index]
            valores_promedio = riesgo_promedio.values
            
            ax.bar(categorias_riesgo, valores_promedio, color=['red', 'orange', 'green'])
            ax.set_title('Porcentaje Promedio de Cuota Inicial por Riesgo')
            ax.set_ylabel('Porcentaje de Cuota Inicial')
            ax.set_xlabel('Nivel de Riesgo')
            plt.xticks(rotation=45)
            st.pyplot(fig)
        
        # Clientes de alto riesgo
        st.subheader("Clientes de Alto Riesgo")
        clientes_alto_riesgo = resultados[resultados["RIESGO_PREDICHO"] == "🟥 ALTO"]
        if len(clientes_alto_riesgo) > 0:
            st.dataframe(clientes_alto_riesgo, use_container_width=True)
        else:
            st.success("No hay clientes en riesgo alto")

# MÓDULO DE COMUNICACIÓN
else:
    st.header("Acciones de Comunicación")
    
    if 'datos_procesados' not in st.session_state:
        st.warning("No hay datos analizados. Por favor, ejecuta primero el análisis en el Módulo Principal.")
    else:
        resultados = st.session_state.resultados
        clientes_alto_riesgo = resultados[resultados["RIESGO_PREDICHO"] == "🟥 ALTO"]
        
        st.subheader(f"Clientes de Alto Riesgo: {len(clientes_alto_riesgo)}")
        
        if len(clientes_alto_riesgo) == 0:
            st.success("No hay clientes en riesgo alto")
        else:
            st.dataframe(clientes_alto_riesgo[["CORREO", "BANCO", "RIESGO_PREDICHO"]])
            
            st.markdown("---")
            st.subheader("Configurar Mensaje")
            
            # Plantilla predeterminada
            plantilla = """Estimado cliente,

Hemos identificado algunos factores de riesgo en su crédito que requieren atención.

Contacte a su asesor para revisar opciones y mantener su crédito en buen estado.

Atentamente,
Gestión de Riesgos"""
            
            opcion = st.radio("Opciones de mensaje:", 
                            ["Usar plantilla predeterminada", "Escribir mensaje personalizado"])
            
            if opcion == "Usar plantilla predeterminada":
                mensaje = st.text_area("Mensaje:", value=plantilla, height=150)
            else:
                mensaje = st.text_area("Mensaje personalizado:", height=150)
            
            st.markdown("---")
            st.subheader("Configuración SMTP")
            
            col1, col2 = st.columns(2)
            with col1:
                smtp_server = st.text_input("Servidor SMTP:", "smtp.gmail.com")
                smtp_port = st.number_input("Puerto:", value=587)
            with col2:
                email_from = st.text_input("Tu correo:")
                email_pass = st.text_input("Contraseña:", type="password")
            
            if st.button("📧 Enviar Correos a Todos"):
                if not mensaje:
                    st.error("Escriba un mensaje primero")
                elif not email_from or not email_pass:
                    st.error("Complete la configuración SMTP")
                else:
                    try:
                        # CONFIGURACIÓN SMTP REAL
                        server = smtplib.SMTP(smtp_server, smtp_port)
                        server.starttls()
                        server.login(email_from, email_pass)
                        
                        enviados = 0
                        progress_bar = st.progress(0)
                        
                        for i, (index, cliente) in enumerate(clientes_alto_riesgo.iterrows()):
                            try:
                                # CREAR CORREO
                                msg = MIMEMultipart()
                                msg['From'] = email_from
                                msg['To'] = cliente["CORREO"]
                                msg['Subject'] = "Importante: Seguimiento de su Crédito"
                                
                                msg.attach(MIMEText(mensaje, 'plain'))
                                
                                # ENVIAR CORREO
                                server.send_message(msg)
                                enviados += 1
                                
                            except Exception as e:
                                st.warning(f"Error con {cliente['CORREO']}: {str(e)}")
                            
                            progress_bar.progress((i + 1) / len(clientes_alto_riesgo))
                        
                        server.quit()
                        st.success(f"✅ Correos enviados: {enviados}/{len(clientes_alto_riesgo)}")
                        
                    except Exception as e:
                        st.error(f"Error de conexión SMTP: {str(e)}")