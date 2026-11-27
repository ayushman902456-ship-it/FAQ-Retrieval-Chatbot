{
  "nbformat": 4,
  "nbformat_minor": 0,
  "metadata": {
    "colab": {
      "provenance": []
    },
    "kernelspec": {
      "name": "python3",
      "display_name": "Python 3"
    },
    "language_info": {
      "name": "python"
    }
  },
  "cells": [
    {
      "cell_type": "code",
      "execution_count": 1,
      "metadata": {
        "id": "AORwIwZef1_1"
      },
      "outputs": [],
      "source": [
        "from sklearn.feature_extraction.text import TfidfVectorizer\n",
        "from sklearn.metrics.pairwise import cosine_similarity"
      ]
    },
    {
      "cell_type": "code",
      "source": [
        "faq_data = [\n",
        "    {\n",
        "        \"question\": \"What is Artificial Intelligence?\",\n",
        "        \"answer\": \"Artificial Intelligence is a technology that allows computers to perform tasks that normally require human intelligence.\"\n",
        "    },\n",
        "    {\n",
        "        \"question\": \"What is Machine Learning?\",\n",
        "        \"answer\": \"Machine Learning is a part of AI that helps computers learn from data.\"\n",
        "    },\n",
        "    {\n",
        "        \"question\": \"How do computers learn from examples?\",\n",
        "        \"answer\": \"Computers learn from examples by finding patterns in data using machine learning algorithms.\"\n",
        "    },\n",
        "    {\n",
        "        \"question\": \"What is Deep Learning?\",\n",
        "        \"answer\": \"Deep Learning is a type of machine learning that uses neural networks.\"\n",
        "    },\n",
        "    {\n",
        "        \"question\": \"What is Python?\",\n",
        "        \"answer\": \"Python is a popular programming language used for AI, websites and data science.\"\n",
        "    },\n",
        "    {\n",
        "        \"question\": \"What is a chatbot?\",\n",
        "        \"answer\": \"A chatbot is a computer program that communicates with users through text or voice.\"\n",
        "    },\n",
        "    {\n",
        "        \"question\": \"What is a dataset?\",\n",
        "        \"answer\": \"A dataset is a collection of information used for analysis and machine learning.\"\n",
        "    },\n",
        "    {\n",
        "        \"question\": \"What is supervised learning?\",\n",
        "        \"answer\": \"Supervised learning is a machine learning method that uses labelled data for training.\"\n",
        "    },\n",
        "    {\n",
        "        \"question\": \"What is unsupervised learning?\",\n",
        "        \"answer\": \"Unsupervised learning finds patterns in data without labelled answers.\"\n",
        "    },\n",
        "    {\n",
        "        \"question\": \"What is Natural Language Processing?\",\n",
        "        \"answer\": \"NLP helps computers understand and process human language.\"\n",
        "    },\n",
        "    {\n",
        "        \"question\": \"What is a neural network?\",\n",
        "        \"answer\": \"A neural network is a computer model inspired by the human brain.\"\n",
        "    },\n",
        "    {\n",
        "        \"question\": \"What is training data?\",\n",
        "        \"answer\": \"Training data is the information used to teach a machine learning model.\"\n",
        "    },\n",
        "    {\n",
        "        \"question\": \"What is classification?\",\n",
        "        \"answer\": \"Classification is the process of placing data into different categories.\"\n",
        "    },\n",
        "    {\n",
        "        \"question\": \"What is prediction in machine learning?\",\n",
        "        \"answer\": \"Prediction means using a trained model to estimate an outcome.\"\n",
        "    },\n",
        "    {\n",
        "        \"question\": \"What is computer vision?\",\n",
        "        \"answer\": \"Computer vision helps computers understand images and videos.\"\n",
        "    }\n",
        "]"
      ],
      "metadata": {
        "id": "3BIzzFm6gSIp"
      },
      "execution_count": 2,
      "outputs": []
    },
    {
      "cell_type": "code",
      "source": [
        "questions = [item[\"question\"] for item in faq_data]\n",
        "\n",
        "vectorizer = TfidfVectorizer()\n",
        "\n",
        "tfidf_matrix = vectorizer.fit_transform(questions)\n",
        "\n",
        "print(\"Questions successfully converted into TF-IDF vectors!\")"
      ],
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "VUODWAsjgjzG",
        "outputId": "f92b7090-d727-487e-c78c-98565a8fc602"
      },
      "execution_count": 3,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Questions successfully converted into TF-IDF vectors!\n"
          ]
        }
      ]
    },
    {
      "cell_type": "code",
      "source": [
        "def chatbot(user_question):\n",
        "\n",
        "    user_vector = vectorizer.transform([user_question])\n",
        "\n",
        "    similarity_scores = cosine_similarity(\n",
        "        user_vector, tfidf_matrix\n",
        "    )\n",
        "\n",
        "    best_match_index = similarity_scores.argmax()\n",
        "\n",
        "    best_score = similarity_scores[0][best_match_index]\n",
        "\n",
        "    threshold = 0.25\n",
        "\n",
        "    if best_score >= threshold:\n",
        "\n",
        "        print(\"\\nMatched FAQ:\")\n",
        "        print(questions[best_match_index])\n",
        "\n",
        "        print(\"\\nAnswer:\")\n",
        "        print(faq_data[best_match_index][\"answer\"])\n",
        "\n",
        "        print(\"\\nSimilarity Score:\")\n",
        "        print(round(best_score, 4))\n",
        "\n",
        "    else:\n",
        "        print(\"\\nSorry! No suitable answer found.\")"
      ],
      "metadata": {
        "id": "JSm2kDwfgrsx"
      },
      "execution_count": 4,
      "outputs": []
    },
    {
      "cell_type": "code",
      "source": [
        "print(\"Welcome to FAQ Retrieval Chatbot!\")\n",
        "\n",
        "while True:\n",
        "\n",
        "    user_question = input(\"\\nAsk your question (type 'exit' to stop): \")\n",
        "\n",
        "    if user_question.lower() == \"exit\":\n",
        "        print(\"Thank you for using FAQ Chatbot!\")\n",
        "        break\n",
        "\n",
        "    chatbot(user_question)"
      ],
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "4lKwMLCphHY6",
        "outputId": "85fb36ee-1657-48ae-c181-9b88d48e75b1"
      },
      "execution_count": null,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Welcome to FAQ Retrieval Chatbot!\n",
            "\n",
            "Ask your question (type 'exit' to stop): what is python\n",
            "\n",
            "Matched FAQ:\n",
            "What is Python?\n",
            "\n",
            "Answer:\n",
            "Python is a popular programming language used for AI, websites and data science.\n",
            "\n",
            "Similarity Score:\n",
            "1.0\n",
            "\n",
            "Ask your question (type 'exit' to stop): what is deep learning\n",
            "\n",
            "Matched FAQ:\n",
            "What is Deep Learning?\n",
            "\n",
            "Answer:\n",
            "Deep Learning is a type of machine learning that uses neural networks.\n",
            "\n",
            "Similarity Score:\n",
            "1.0\n"
          ]
        }
      ]
    }
  ]
}
