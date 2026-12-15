
from concurrent.futures import ThreadPoolExecutor

from config.llm import llm, tavily_search
from graph.state import NexusState, ClaimsToVerify

from agents.utils import (
    response_to_text,
    format_search_results,
    format_evidence
)


claims_llm = llm.with_structured_output(ClaimsToVerify)


def fact_checker_agent(state: NexusState):

    print("\n[FACT-CHECKER AGENT] Verifying factual claims...")

    analysis_data = state.get("analysis_result", "")

    if not analysis_data:
        analysis_data = state.get("research_result", "")

    if not analysis_data:
        analysis_data = state.get("objective", "")

    # Step 1: Extract claims

    claim_prompt = f"""
You are the claim extraction component of Nexus AI.

Identify up to THREE important factual claims that can be
verified using external evidence.

Choose claims that are:

- Specific and factual.
- Important to the user's objective.
- Possible to investigate using web search.

Do not select opinions, predictions, vague statements,
or purely subjective conclusions.

MATERIAL:
{analysis_data}
"""

    claim_response = claims_llm.invoke(claim_prompt)

    claims = ClaimsToVerify.model_validate(
        claim_response
    ).claims[:3]

    if not claims:

        return {
            "fact_check_result": (
                "No specific, externally verifiable factual claims "
                "were identified."
            ),
            "execution_log": [
                "Fact-Checker Agent: no verifiable claims identified"
            ]
        }

    # Step 2: Search for evidence in parallel

    def check_claim(item):

        index, claim = item

        print(
            f"[FACT-CHECKER] Checking claim {index}/{len(claims)}"
        )

        try:

            search_response = tavily_search.invoke({
                "query": (
                    f"Find reliable evidence to verify or "
                    f"challenge this claim: {claim}"
                )
            })

            results = format_search_results(search_response)

            evidence = format_evidence(results)

            if not evidence:
                evidence = "No relevant search evidence was returned."

        except Exception as error:

            evidence = f"Evidence search failed: {error}"

        return f"""
CLAIM {index}:
{claim}

SEARCH EVIDENCE:
{evidence}
"""

    with ThreadPoolExecutor(
        max_workers=len(claims)
    ) as executor:

        verification_material = list(
            executor.map(
                check_claim,
                enumerate(claims, start=1)
            )
        )

    all_evidence = "\n\n".join(verification_material)

    # Step 3: Evaluate evidence

    fact_check_prompt = f"""
You are the Fact-Checker Agent of Nexus AI.

USER OBJECTIVE:
{state.get("objective", "")}

CLAIMS AND RETRIEVED EVIDENCE:
{all_evidence}

Evaluate each claim using ONLY the supplied evidence.

For every claim, provide:

1. Claim
2. Verdict
3. Explanation
4. Supporting or contradicting evidence
5. Source URLs

Use one of these verdicts:

- Supported
- Partially Supported
- Contradicted
- Not Verified

IMPORTANT RULES:

- Not Verified does not mean False.
- Do not treat search snippets as conclusive proof.
- Do not invent sources, URLs, or evidence.
- If evidence is weak or conflicting, say so.
- Preserve the URLs supplied in the evidence.
- Do not claim certainty beyond the evidence.

Finish with an overall fact-checking summary.

Write in Markdown.
"""

    fact_report = response_to_text(
        llm.invoke(fact_check_prompt)
    )

    print("[FACT-CHECKER AGENT] Verification completed.")

    return {
        "fact_check_result": fact_report,
        "execution_log": [
            "Fact-Checker Agent completed",
            f"Extracted and checked {len(claims)} claims"
        ]
    }
