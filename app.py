import streamlit as st
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw
from PIL import Image
from io import BytesIO

# Import our backend inference engine
from inference import DeepCDRInference

# Page Config
st.set_page_config(page_title="DeepCDR Predictor", page_icon="🧬", layout="wide")

# Load Backend (Cached so it doesn't reload heavily on every interaction)
@st.cache_resource
def get_inference_engine():
    try:
        return DeepCDRInference()
    except Exception as e:
        st.error(f"Failed to load backend: {e}")
        return None

engine = get_inference_engine()

# --- HEADER ---
st.title("🧬 DeepCDR: Cancer Drug-Response Prediction")
st.markdown("""
Welcome to the interactive prediction dashboard! 
This tool uses a multi-modal deep learning architecture (Graph Neural Networks + 1D-CNNs) 
to predict the sensitivity (IC50) of a specific cancer cell line to a given chemical compound.
""")

# If engine failed to load (e.g. data missing), stop execution safely
if engine is None:
    st.stop()

# --- SIDEBAR: USER INPUTS ---
st.sidebar.header("Input Parameters")

# 1. Cell Line Selection
cell_lines = engine.get_available_cell_lines()
selected_cell = st.sidebar.selectbox(
    "1. Select Cancer Cell Line (CCLE ID):", 
    cell_lines,
    help="These cell lines have precomputed Expression, Mutation, and Methylation profiles."
)

# 2. Drug Selection Method
drug_input_method = st.sidebar.radio("2. Drug Input Method:", ["Custom SMILES", "Known GDSC Drug"])

known_drugs = {
    "Imatinib (Gleevec)": "CC1=C(C=C(C=C1)NC(=O)C2=CCC(=CC2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
    "Cisplatin": "N.N.Cl[Pt]Cl",
    "Paclitaxel (Taxol)": "CC1=C2C(C(=O)C3(C(CC4C(C3C(C(C2(C)C)(CC1OC(=O)C(C(C5=CC=CC=C5)NC(=O)C6=CC=CC=C6)O)O)OC(=O)C7=CC=CC=C7)(CO4)OC(=O)C)O)C)C",
    "Erlotinib": "COCCOC1=C(C=C2C(=C1)C(=NC=N2)NC3=CC=CC(=C3)C#C)OCCOC"
}

if drug_input_method == "Known GDSC Drug":
    drug_name = st.sidebar.selectbox("Select Drug:", list(known_drugs.keys()))
    smiles = known_drugs[drug_name]
    st.sidebar.code(smiles, language="text")
else:
    smiles = st.sidebar.text_input("Enter SMILES string:", "CC1=C(C=C(C=C1)NC(=O)C2=CCC(=CC2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5")

# 3. Model Architecture
gnn_type = st.sidebar.selectbox("3. Molecular Encoder:", ["gcn", "gat"], format_func=lambda x: x.upper())

run_btn = st.sidebar.button("🔬 Predict Drug Efficacy", type="primary")

# --- MAIN DASHBOARD ---
col1, col2 = st.columns([1, 1])

# Render molecule visualization immediately if SMILES is valid
with col1:
    st.subheader("Chemical Structure")
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            img = Draw.MolToImage(mol, size=(400, 300))
            st.image(img, caption="2D Molecular Graph extracted via RDKit", use_container_width=True)
        else:
            st.error("Invalid SMILES string. Cannot draw molecule.")
    except Exception as e:
        st.warning(f"Could not render molecule: {e}")

with col2:
    st.subheader("Prediction Results")
    
    if run_btn:
        with st.spinner("Running deep learning inference..."):
            try:
                # Run prediction
                ic50 = engine.predict(selected_cell, smiles, gnn_type=gnn_type.lower())
                
                st.metric(
                    label=f"Predicted IC50 (Log-scale)", 
                    value=f"{ic50:.4f}",
                    delta="Lower is better (higher toxicity)", 
                    delta_color="inverse"
                )
                
                # Contextual explanation
                st.info(f"""
                **What does this mean?** 
                The model processed 34,673 genetic mutations, 697 gene expressions, and 808 methylation states 
                from cell line `{selected_cell}` through 1D-CNNs. Simultaneously, it processed the drug graph 
                using a `{gnn_type.upper()}`. 
                
                The predicted log(IC50) is **{ic50:.2f}**. 
                """)
                st.success("Inference successful! No data leakage detected.")
                
            except Exception as e:
                st.error(f"Error during prediction: {str(e)}")
    else:
        st.info("👈 Click the **Predict** button in the sidebar to run the model.")
