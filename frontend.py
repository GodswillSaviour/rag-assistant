import gradio as gr
import requests


API_URL = "http://127.0.0.1:8000/ask"


def chatbot(message, history):
    formatted_history = []

    for item in history:
        content = item["content"]

        if isinstance(content, list):
            content = " ".join(
                part["text"]
                for part in content
                if part.get("type") == "text"
            )

        formatted_history.append({
            "role": item["role"],
            "content": content
        })

    try:
        response = requests.post(
            API_URL,
            json={
                "question": message,
                "history": formatted_history
            },
            timeout=60
        )

        response.raise_for_status()

        data = response.json()

        answer = data["answer"]
        sources = data["sources"]

        if sources:
            source_text = "\n".join(
            f"- {source}" for source in sources
            )

            answer += f"\n\n**Retrieved sources:**\n{source_text}"

        return answer


    except requests.exceptions.Timeout:
        return "The request took too long. Please try again."

    except requests.exceptions.ConnectionError:
        return "Unable to connect to the backend server."

    except requests.exceptions.HTTPError:
        return "The server encountered an error. Please try again."

    except requests.exceptions.RequestException:
        return "Something went wrong. Please try again."


demo = gr.ChatInterface(
    fn=chatbot,
    title="NovaTech AI Assistant",
    description="Ask questions about NovaTech products, delivery and refund policies.",
    examples=[
        "How much does the NovaPhone X cost?",
        "What is your refund policy?",
        "Do you offer free delivery?"
    ]
)

if __name__ == "__main__":
    demo.launch()