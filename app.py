
import streamlit as st
import joblib
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Predictor Precios Airbnb CDMX",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 Predictor de Precios Airbnb - Ciudad de México")
st.markdown("Estima el precio nightly de tu propiedad basado en características clave")
st.markdown("---")

# Cargar modelo y scaler
@st.cache_resource
def cargar_recursos():
    try:
        modelo = joblib.load('mejor_modelo.joblib')
        scaler = joblib.load('scaler.joblib')
        return modelo, scaler, None
    except Exception as e:
        return None, None, str(e)

modelo, scaler, error = cargar_recursos()

if error or modelo is None:
    st.error(f"❌ Error cargando modelo: {error}")
    st.info("Asegúrate de que `mejor_modelo.joblib` y `scaler.joblib` estén en la carpeta")
    st.stop()

# SIDEBAR - Parámetros de entrada
st.sidebar.header("📝 Características de la Propiedad")
st.sidebar.markdown("---")

# Tipo de Habitación
room_type = st.sidebar.selectbox(
    "Tipo de Habitación",
    ["Entire home/apt", "Private room", "Shared room", "Hotel room"],
    help="¿Qué tipo de alojamiento ofrece tu propiedad?"
)

# Alcaldía/Vecindario
neighbourhood = st.sidebar.selectbox(
    "Alcaldía (Ubicación)",
    ["Cuauhtémoc", "Miguel Hidalgo", "Benito Juárez", "Coyoacán", 
     "Álvaro Obregón", "Venustiano Carranza", "Tlalpan", "Gustavo A. Madero",
     "Iztacalco", "Cuajimalpa de Morelos", "La Magdalena Contreras", 
     "Iztapalapa", "Milpa Alta", "Tláhuac", "Xochimilco", "Azcapotzalco"],
    help="¿En qué alcaldía se encuentra tu propiedad?"
)

st.sidebar.markdown("---")

# Noches Mínimas
minimum_nights = st.sidebar.slider(
    "Noches Mínimas de Estancia",
    min_value=1,
    max_value=365,
    value=3,
    step=1,
    help="Mínimo de noches consecutivas que requieres para una reserva"
)

# Disponibilidad en el Año
availability_365 = st.sidebar.slider(
    "Disponibilidad en el Año (días)",
    min_value=0,
    max_value=365,
    value=200,
    step=10,
    help="Aproximadamente cuántos días al año estará disponible tu propiedad"
)

# Propiedades del Host
calculated_host_listings_count = st.sidebar.slider(
    "Número de Propiedades que Tendrás en Airbnb",
    min_value=1,
    max_value=50,
    value=1,
    step=1,
    help="¿Cuántas propiedades planeas listar en total en Airbnb?"
)

st.sidebar.markdown("---")

# CREAR DATAFRAME CON CARACTERÍSTICAS
input_data = pd.DataFrame({
    'id': [0],
    'host_id': [0],
    'latitude': [19.4326],
    'longitude': [-99.1332],
    'minimum_nights': [minimum_nights],
    'number_of_reviews': [0],  # Para propiedad nueva = 0
    'reviews_per_month': [0.0],  # Para propiedad nueva = 0
    'calculated_host_listings_count': [calculated_host_listings_count],
    'availability_365': [availability_365],
    'number_of_reviews_ltm': [0],  # Para propiedad nueva = 0
})

# One-hot encoding para room_type
room_types = ["Entire home/apt", "Hotel room", "Private room", "Shared room"]
for room in room_types:
    input_data[f'room_type_{room}'] = 1 if room == room_type else 0

# One-hot encoding para neighbourhood
neighbourhoods = ["Azcapotzalco", "Benito Juárez", "Coyoacán", "Cuajimalpa de Morelos",
                  "Cuauhtémoc", "Gustavo A. Madero", "Iztacalco", "Iztapalapa",
                  "La Magdalena Contreras", "Miguel Hidalgo", "Milpa Alta", "Tlalpan",
                  "Tláhuac", "Venustiano Carranza", "Xochimilco", "Álvaro Obregón"]
for n in neighbourhoods:
    input_data[f'neighbourhood_{n}'] = 1 if n == neighbourhood else 0

# PREDICCIÓN
try:
    input_scaled = scaler.transform(input_data)
    prediction = modelo.predict(input_scaled)[0]
except Exception as e:
    st.error(f"Error en predicción: {e}")
    st.stop()

# MOSTRAR RESULTADO
col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="💰 Precio Estimado (Nightly)",
        value=f"${prediction:,.0f}",
    )

with col2:
    st.metric(
        label="🏠 Tipo de Alojamiento",
        value=room_type,
    )

with col3:
    st.metric(
        label="📍 Alcaldía",
        value=neighbourhood,
    )

st.markdown("---")

# RESUMEN DE INFORMACIÓN
col_info1, col_info2, col_info3 = st.columns(3)

with col_info1:
    st.markdown("### 📋 Política de Reservas")
    st.write(f"**Mínimo de Noches:** {minimum_nights} noche(s)")
    ocupacion_pct = (availability_365 / 365 * 100)
    st.write(f"**Disponibilidad:** {availability_365} días/año ({ocupacion_pct:.0f}%)")

with col_info2:
    st.markdown("### 🔍 Gestión del Host")
    st.write(f"**Total de Propiedades:** {calculated_host_listings_count}")
    st.write(f"**Propiedades Nuevas:** ✅ Esta es tu primera")

with col_info3:
    st.markdown("### 📊 Modelo de IA")
    st.write(f"**Precisión (R²):** 0.67")
    st.write(f"**Error Promedio:** ±$8,631")

st.markdown("---")

# INFORMACIÓN ADICIONAL
st.markdown("""
### ⚠️ Acerca de esta Predicción

- **Datos de Entrenamiento:** 26,401 propiedades Airbnb en CDMX
- **Algoritmo:** Random Forest Regressor
- **Consideraciones:** 
  - Esta es una estimación basada en propiedades similares
  - Factores externos (eventos, temporada, promociones) pueden afectar el precio real
  - Revisa propiedades similares en tu zona para validar el resultado
  - El precio puede variar según demanda actual

---
*Developed by: Robinson Ochoa - Sergio Mejia- Juan Saenz | 2025*
""")
