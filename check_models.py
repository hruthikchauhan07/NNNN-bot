import google.generativeai as genai
import os

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

for m in genai.list_models():
    if "generateContent" in m.supported_generation_methods:
        print(m.name)


        #A930262_camera_192_168_0_6_20260102_102815_345.jpg   - > KK210bkt
        #A934297_camera_192_168_0_6_20260121_142601_017.jpg  -> KK210bkt