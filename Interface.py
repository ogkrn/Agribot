from langchain_community.vectorstores import FAISS
from langchain_community.llms import HuggingFacePipeline
from langchain.chains import RetrievalQA
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from transformers import BitsAndBytesConfig, AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain.prompts import PromptTemplate
import gradio as gr
import torch

# --- Load sentence transformer embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.load_local("chat/faiss_index_file", embeddings, allow_dangerous_deserialization=True)

# --- Phi-2 Quantized Config (4-bit),
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    llm_int8_threshold=6.0,
)

model_id = "microsoft/phi-2"
tokenizer = AutoTokenizer.from_pretrained(model_id)

# --- GPU
device = 0 if torch.cuda.is_available() else -1
device_map = "auto" if torch.cuda.is_available() else None

# --- Load the quantized model
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map=device_map,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    trust_remote_code=True
)

# --- HF pipeline for text generation

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=256,       # Reduced for speed (faster inference)
    do_sample=True,
    temperature=0.3,
)

llm = HuggingFacePipeline(pipeline=pipe)

# --- Custom prompt (clean + focused)
custom_prompt = PromptTemplate.from_template("""You are an expert agricultural assistant.

Use the context below to answer the user's question. Be clear, accurate, and avoid repeating or guessing.

Context:
{context}

Question:
{question}

Answer:""")
# --- RetrievalQA chain with top 3 chunks for speed/precision
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
    chain_type="stuff",
    chain_type_kwargs={"prompt": custom_prompt}
)

# --- Clean model output
def clean_answer(result: dict) -> str:
    answer = result.get("result", "")
    
    if "Answer:" in answer:
        return answer.split("Answer:")[-1].strip()
    
    elif "The correct option is" in answer:
        answer = answer.replace("The correct option is", "").strip()

    elif "Helpful Answer:" in answer:
        return answer.split("Helpful Answer:")[-1].strip()
    
    return answer.strip()

# --- Gradio chatbot interface
def chatbot(query):
    try:
        result = qa_chain.invoke(query)
        return clean_answer(result)
    except Exception as e:
        print(f"Error in chatbot: {e}")
        return "❌ Error: " + str(e)

# --- Launch Gradio
gr.Interface(
    fn=chatbot,
    inputs="text",
    outputs="text",
    title="🌾 AgriBot: Hindi + English Assistant",
    theme="default",
).launch()
