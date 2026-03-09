#rag_nda_bot.py

import streamlit as st
from nda_rag_bot import (
    load_templates,
    TemplateStore,
    default_state,
    fill_template,
    llm_rewrite
)
from pdf_generator import generate_pdf

# ------------------ Setup ------------------
st.set_page_config(page_title="AI NDA Generator", layout="wide")
st.title("AI NDA Generator (Working+txt+faiss+groqAPI)")

# Load templates once
@st.cache_resource
def init_store():
    names, docs = load_templates()
    store = TemplateStore(docs)
    return names, docs, store

template_names, template_docs, template_store = init_store()

# ------------------ Session State ------------------
if "nda_document" not in st.session_state:
    st.session_state.nda_document = ""

# ------------------ Input Form ------------------
with st.form("nda_form"):

    col1, col2 = st.columns(2)

    with col1:
        disclosing_party = st.text_input("Disclosing Party")
        disclosing_address = st.text_input("Disclosing Address")
        receiving_party = st.text_input("Receiving Party")
        receiving_address = st.text_input("Receiving Address")

    with col2:
        purpose = st.text_area("Purpose")
        nda_type = st.selectbox("Agreement Type", ["mutual", "unilateral"])
        duration = st.number_input("Duration (years)", 1, 10, 2)
        jurisdiction = st.text_input("Governing Law")
        effective_date = st.text_input("Effective Date")

    st.subheader("Signatories (Optional)")
    col3, col4 = st.columns(2)

    with col3:
        sign_dis_name = st.text_input("Disclosing Signatory Name")
        sign_dis_title = st.text_input("Disclosing Signatory Title")

    with col4:
        sign_rec_name = st.text_input("Receiving Signatory Name")
        sign_rec_title = st.text_input("Receiving Signatory Title")

    submitted = st.form_submit_button("Generate NDA")

# ------------------ Generate ------------------
if submitted:

    state = default_state()
    state.update({
        "disclosing_party": disclosing_party,
        "disclosing_address": disclosing_address,
        "receiving_party": receiving_party,
        "receiving_address": receiving_address,
        "purpose": purpose,
        "nda_type": nda_type,
        "duration": duration,
        "jurisdiction": jurisdiction,
        "effective_date": effective_date,
        "signatory_disclosing_name": sign_dis_name,
        "signatory_disclosing_title": sign_dis_title,
        "signatory_receiving_name": sign_rec_name,
        "signatory_receiving_title": sign_rec_title,
    })

    # Retrieve best matching template — include NDA type for better matching
    query = f"{nda_type} NDA agreement template for {purpose} governed by {jurisdiction}"
    template = template_store.retrieve(query, k=1)[0]

    # Fill template instantly
    document = fill_template(template, state)
    st.session_state.nda_document = document

# ------------------ Display NDA ------------------
if st.session_state.nda_document:

    st.subheader("Generated NDA")
    st.text_area(
        "Document",
        st.session_state.nda_document,
        height=400
    )
    
    #Download PDF

    pdf_path = generate_pdf(st.session_state.nda_document)

    with open(pdf_path, "rb") as f:
        st.download_button(
        label="Download as PDF",
        data=f,
        file_name="nda_document.pdf",
        mime="application/pdf"
    )

    st.divider()

    # ------------------ Edit Section ------------------
    st.subheader("Modify Document")
    edit_instruction = st.text_input("Describe changes (e.g., 'Make duration 3 years and add strict liability clause')")

    if st.button("Apply Edit") and edit_instruction:

        with st.spinner("Applying edit via Groq..."):
            updated_doc = llm_rewrite(
                st.session_state.nda_document,
                edit_instruction
            )
            st.session_state.nda_document = updated_doc

        st.success("Document updated!")
        st.rerun()
