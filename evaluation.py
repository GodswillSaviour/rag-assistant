from pathlib import Path
from dotenv import load_dotenv
from time import perf_counter

from retrieval import (
    get_collection,
    retrieve_context,
    extract_sources,
    build_prompt,
    generate_response
)



evaluation_dataset = [
    {
        "question": "How much does the NovaPhone X cost?",
        "expected_answer": "NGN 350,000",
        "expected_sources": ["products.md"]
    },
    {
        "question": "When was NovaTech founded?",
        "expected_answer": "2022",
        "expected_sources": ["company.md"]
    },
    {
        "question": "How long does delivery outside Lagos take?",
        "expected_answer": "3 to 5 business days",
        "expected_sources": ["delivery_policy.md"]
    },
    {
        "question": "How long does it take to process a refund?",
        "expected_answer": "5 business days",
        "expected_sources": ["refund_policy.md"]
    },
    {
        "question": "Does the NovaBook Pro qualify for free delivery?",
        "expected_answer": "Yes",
        "expected_sources": [
            "products.md",
            "delivery_policy.md"
        ]
    }
]

print(f"Total evaluation questions: {len(evaluation_dataset)}")


def calculate_precision(retrieved_sources, expected_sources):
    retrieved = set(retrieved_sources)
    expected = set(expected_sources)

    if not retrieved:
        return 0.0

    relevant = retrieved.intersection(expected)

    return len(relevant) / len(retrieved)


def calculate_recall(retrieved_sources, expected_sources):
    retrieved = set(retrieved_sources)
    expected = set(expected_sources)

    if not expected:
        return 0.0

    relevant = retrieved.intersection(expected)

    return len(relevant) / len(expected)



def calculate_reciprocal_rank(retrieved_sources, expected_sources):

    for rank, source in enumerate(retrieved_sources, start=1):

        if source in expected_sources:
            return 1 / rank

    return 0.0




def calculate_answer_correctness(generated_answer, expected_answer):

    generated = generated_answer.lower().strip()

    expected = expected_answer.lower().strip()

    if expected in generated:
        return 1.0

    return 0.0



def calculate_faithfulness(generated_answer, results):

    context = "\n\n".join(results["documents"][0])

    prompt = f"""
You are a RAG evaluation assistant.

Evaluate the faithfulness of the generated answer
based only on the provided context.

Instructions:
1. Identify all factual claims in the answer.
2. Determine which claims are supported by the context.
3. Divide the number of supported claims by the
   total number of factual claims.
4. If there are no factual claims, return 0.0.
5. Return only a numerical score between 0 and 1.

Context:
{context}

Generated answer:
{generated_answer}
"""

    score = float(generate_response(prompt).strip())

    if not 0 <= score <= 1:
        raise ValueError("Invalid faithfulness score")

    return score



def calculate_answer_relevance(question, generated_answer):

    prompt = f"""
You are a RAG evaluation assistant.

Evaluate how directly the generated answer
addresses the user's question.

Scoring guidelines:
1.0 - Fully addresses the question.
0.75 - Mostly addresses the question.
0.5 - Partially addresses the question.
0.25 - Barely addresses the question.
0.0 - Completely irrelevant.

Evaluate relevance, not factual correctness.

Return only a numerical score between 0 and 1.

Question:
{question}

Generated answer:
{generated_answer}
"""

    score = float(generate_response(prompt).strip())

    if not 0 <= score <= 1:
        raise ValueError("Invalid relevance score")

    return score



def evaluate_retrieval():
    load_dotenv()

    collection = get_collection()

    precision_scores = []
    recall_scores = []
    rr_scores = []

    for item in evaluation_dataset:
        question = item["question"]
        expected_sources = item["expected_sources"]

        results = retrieve_context(question, collection)

        sources = extract_sources(results)

        retrieved_sources = [
            Path(source).name for source in sources
        ]

        precision = calculate_precision(
            retrieved_sources, expected_sources
        )

        recall = calculate_recall(
            retrieved_sources, expected_sources
        )

        rr = calculate_reciprocal_rank(
            retrieved_sources, expected_sources
        )

        precision_scores.append(precision)
        recall_scores.append(recall)
        rr_scores.append(rr)

        print(f"\nQuestion: {question}")
        print(f"Expected sources: {expected_sources}")
        print(f"Retrieved sources: {retrieved_sources}")
        print(f"Precision: {precision:.2%}")
        print(f"Recall: {recall:.2%}")
        print(f"Reciprocal Rank: {rr:.4f}")

    print("\n--- Overall Evaluation ---")

    print(f"Mean Precision: {sum(precision_scores) / len(precision_scores):.2%}")
    print(f"Mean Recall: {sum(recall_scores) / len(recall_scores):.2%}")
    print(f"MRR: {sum(rr_scores) / len(rr_scores):.4f}")



def evaluate_generation():
    load_dotenv()

    collection = get_collection()

    correctness_scores = []
    faithfulness_scores = []
    relevance_scores = []

    retrieval_latencies = []
    generation_latencies = []
    total_latencies = []

    for item in evaluation_dataset:
        question = item["question"]
        expected_answer = item["expected_answer"]

        # Measure retrieval latency
        start_time = perf_counter()

        results = retrieve_context(question, collection)

        retrieval_latency = perf_counter() - start_time

        prompt = build_prompt(question, results)

        # Measure generation latency
        generation_start = perf_counter()

        generated_answer = generate_response(prompt)

        generation_latency = perf_counter() - generation_start

        # Measure total response latency
        total_latency = perf_counter() - start_time

        retrieval_latencies.append(retrieval_latency)
        generation_latencies.append(generation_latency)
        total_latencies.append(total_latency)

        # Evaluate correctness
        score = calculate_answer_correctness(
            generated_answer,
            expected_answer
        )

        correctness_scores.append(score)

        # Evaluate faithfulness
        faithfulness = calculate_faithfulness(
            generated_answer,
            results
        )

        faithfulness_scores.append(faithfulness)

        # Evaluate answer relevance
        relevance = calculate_answer_relevance(
            question,
            generated_answer
        )

        relevance_scores.append(relevance)

        # Display individual results
        print(f"\nQuestion: {question}")
        print(f"Expected answer: {expected_answer}")
        print(f"Generated answer: {generated_answer}")
        print(f"Correctness: {score:.2%}")
        print(f"Faithfulness: {faithfulness:.2%}")
        print(f"Answer Relevance: {relevance:.2%}")

        print(f"Retrieval Latency: {retrieval_latency:.2f}s")
        print(f"Generation Latency: {generation_latency:.2f}s")
        print(f"Total Latency: {total_latency:.2f}s")

    # Calculate average evaluation scores
    mean_correctness = (
        sum(correctness_scores) / len(correctness_scores)
    )

    mean_faithfulness = (
        sum(faithfulness_scores) / len(faithfulness_scores)
    )

    mean_relevance = (
        sum(relevance_scores) / len(relevance_scores)
    )

    # Calculate average latencies
    mean_retrieval_latency = (
        sum(retrieval_latencies) / len(retrieval_latencies)
    )

    mean_generation_latency = (
        sum(generation_latencies) / len(generation_latencies)
    )

    mean_total_latency = (
        sum(total_latencies) / len(total_latencies)
    )

    # Display generation evaluation summary
    print("\n--- Generation Evaluation ---")
    print(f"Mean Correctness: {mean_correctness:.2%}")
    print(f"Mean Faithfulness: {mean_faithfulness:.2%}")
    print(f"Mean Answer Relevance: {mean_relevance:.2%}")

    # Display latency evaluation summary
    print("\n--- Latency Evaluation ---")
    print(f"Mean Retrieval Latency: {mean_retrieval_latency:.2f}s")
    print(f"Mean Generation Latency: {mean_generation_latency:.2f}s")
    print(f"Mean Total Latency: {mean_total_latency:.2f}s")


def evaluate_rag():
    load_dotenv()

    collection = get_collection()

    precision_scores = []
    recall_scores = []
    rr_scores = []

    correctness_scores = []
    faithfulness_scores = []
    relevance_scores = []

    retrieval_latencies = []
    generation_latencies = []
    total_latencies = []

    for item in evaluation_dataset:
        question = item["question"]
        expected_sources = item["expected_sources"]
        expected_answer = item["expected_answer"]

        # Retrieve context only once
        start_time = perf_counter()

        results = retrieve_context(question, collection)

        retrieval_latency = perf_counter() - start_time

        # Generate answer
        prompt = build_prompt(question, results)

        generation_start = perf_counter()

        generated_answer = generate_response(prompt)

        generation_latency = perf_counter() - generation_start
        total_latency = perf_counter() - start_time

        # Extract retrieved sources
        sources = extract_sources(results)

        retrieved_sources = [
            Path(source).name for source in sources
        ]

        # Retrieval evaluation
        precision = calculate_precision(
            retrieved_sources, expected_sources
        )

        recall = calculate_recall(
            retrieved_sources, expected_sources
        )

        rr = calculate_reciprocal_rank(
            retrieved_sources, expected_sources
        )

        # Generation evaluation
        correctness = calculate_answer_correctness(
            generated_answer, expected_answer
        )

        faithfulness = calculate_faithfulness(
            generated_answer, results
        )

        relevance = calculate_answer_relevance(
            question, generated_answer
        )

        # Store evaluation scores
        precision_scores.append(precision)
        recall_scores.append(recall)
        rr_scores.append(rr)

        correctness_scores.append(correctness)
        faithfulness_scores.append(faithfulness)
        relevance_scores.append(relevance)

        retrieval_latencies.append(retrieval_latency)
        generation_latencies.append(generation_latency)
        total_latencies.append(total_latency)

        # Display individual results
        print(f"\nQuestion: {question}")
        print(f"Expected Sources: {expected_sources}")
        print(f"Retrieved Sources: {retrieved_sources}")
        print(f"Expected Answer: {expected_answer}")
        print(f"Generated Answer: {generated_answer}")

        print(f"Precision: {precision:.2%}")
        print(f"Recall: {recall:.2%}")
        print(f"Reciprocal Rank: {rr:.4f}")

        print(f"Correctness: {correctness:.2%}")
        print(f"Faithfulness: {faithfulness:.2%}")
        print(f"Answer Relevance: {relevance:.2%}")

        print(f"Retrieval Latency: {retrieval_latency:.2f}s")
        print(f"Generation Latency: {generation_latency:.2f}s")
        print(f"Total Latency: {total_latency:.2f}s")

    # Overall retrieval performance
    print("\n--- Retrieval Evaluation ---")
    print(f"Mean Precision: {sum(precision_scores) / len(precision_scores):.2%}")
    print(f"Mean Recall: {sum(recall_scores) / len(recall_scores):.2%}")
    print(f"MRR: {sum(rr_scores) / len(rr_scores):.4f}")

    # Overall generation performance
    print("\n--- Generation Evaluation ---")
    print(f"Mean Correctness: {sum(correctness_scores) / len(correctness_scores):.2%}")
    print(f"Mean Faithfulness: {sum(faithfulness_scores) / len(faithfulness_scores):.2%}")
    print(f"Mean Answer Relevance: {sum(relevance_scores) / len(relevance_scores):.2%}")

    # Overall latency performance
    print("\n--- Latency Evaluation ---")
    print(f"Mean Retrieval Latency: {sum(retrieval_latencies) / len(retrieval_latencies):.2f}s")
    print(f"Mean Generation Latency: {sum(generation_latencies) / len(generation_latencies):.2f}s")
    print(f"Mean Total Latency: {sum(total_latencies) / len(total_latencies):.2f}s")

if __name__ == "__main__":
    evaluate_rag()