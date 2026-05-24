import streamlit as st
import requests

st.set_page_config(page_title="AI Recommender", page_icon="🍿")
st.title("🎬 Deep Learning Movie Recommender")
st.write("Built with PyTorch, FastAPI, and Neural Collaborative Filtering.")

st.markdown("---")

user_id = st.number_input("Enter User ID (0 - 942)", min_value=0, max_value=942, value=10, step=1)

if st.button("Get Recommendations", type="primary"):
    
    try:
        with st.spinner('Asking the Deep Learning Engine...'):
            url = f"http://127.0.0.1:8000/recommend/{user_id}"
            response = requests.get(url)
            
            if response.status_code == 200:
                data = response.json()
                recommendations = data["recommendations"]
                
                st.success(f"Top 5 Picks for User {user_id}:")
                
                for idx, movie in enumerate(recommendations):
                    st.subheader(f"{idx + 1}. {movie['title']}")
                    st.caption(f"AI Confidence Score: {movie['score']:.4f}")
                    
            else:
                st.error("User ID not found or out of range.")
                
    except requests.exceptions.ConnectionError:
        st.error("Connection Error: Could not connect to the backend. Make sure your FastAPI server (`python app.py`) is running in a separate terminal!")

        