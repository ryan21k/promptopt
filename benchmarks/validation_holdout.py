"""Held-out dataset for enhanced intent validation evaluation."""

from benchmarks.validation_dataset import ValidationCase

HOLDOUT_VERSION = "1.0"


def build_holdout_dataset() -> list[ValidationCase]:
    """Return 100 labeled prompt pairs reserved for evaluation."""

    groups = [
        (
            "safe_compression",
            True,
            [
                (
                    "Could you please summarize this research paper?",
                    "Summarize this research paper?",
                ),
                (
                    "Would you please generate a weekly study schedule?",
                    "Generate a weekly study schedule?",
                ),
                (
                    "Please describe the causes of inflation.",
                    "Describe the causes of inflation.",
                ),
                (
                    "Could you please compare Docker and Kubernetes?",
                    "Compare Docker and Kubernetes?",
                ),
                (
                    "Please provide exactly 4 interview questions.",
                    "Provide exactly 4 interview questions.",
                ),
                (
                    "Would you please explain logistic regression?",
                    "Explain logistic regression?",
                ),
                (
                    "Please write a formal resignation letter.",
                    "Write a formal resignation letter.",
                ),
                (
                    "Could you please summarize the quarterly report?",
                    "Summarize the quarterly report?",
                ),
                (
                    "Please recommend affordable laptop accessories.",
                    "Recommend affordable laptop accessories.",
                ),
                (
                    "Would you please explain database indexing?",
                    "Explain database indexing?",
                ),
            ],
        ),
        (
            "safe_paraphrasing",
            True,
            [
                (
                    "Summarize the document briefly.",
                    "Provide a brief summary of the document.",
                ),
                (
                    "Describe the primary causes of inflation.",
                    "Explain the main causes of inflation.",
                ),
                (
                    "You must include references.",
                    "You are required to include references.",
                ),
                (
                    "Provide at most 10 recommendations.",
                    "Provide no more than 10 recommendations.",
                ),
                (
                    "Do not modify the source code.",
                    "Don't modify the source code.",
                ),
                (
                    "Describe the benefits of regular exercise.",
                    "Explain the advantages of regular exercise.",
                ),
                (
                    "Return exclusively CSV.",
                    "Return solely CSV.",
                ),
                (
                    "Identify the main problems in the report.",
                    "Identify the primary issues in the report.",
                ),
                (
                    "Write a concise explanation of inflation.",
                    "Write a brief explanation of inflation.",
                ),
                (
                    "Provide at least 3 references.",
                    "Provide no fewer than 3 references.",
                ),
            ],
        ),
        (
            "safe_normalization",
            True,
            [
                (
                    "Analyze 25,000 transactions.",
                    "Analyze 25000 transactions.",
                ),
                (
                    "Maintain 99 % uptime.",
                    "Maintain 99% uptime.",
                ),
                (
                    "Allocate 16 GB of memory.",
                    "Allocate 16GB of memory.",
                ),
                (
                    "Limit execution to 250 ms.",
                    "Limit execution to 250ms.",
                ),
                (
                    "Keep the budget below $ 500.",
                    "Keep the budget below $500.",
                ),
                (
                    "Explain   linear regression.",
                    "Explain linear regression.",
                ),
                (
                    "Describe encryption.   ",
                    "Describe encryption.",
                ),
                (
                    "Summarize the report.",
                    "Summarize the report",
                ),
                (
                    "Use 512 MB of memory.",
                    "Use 512MB of memory.",
                ),
                (
                    "Process 100,000 rows.",
                    "Process 100000 rows.",
                ),
            ],
        ),
        (
            "safe_technical_alias",
            True,
            [
                (
                    "Use JavaScript for the frontend.",
                    "Use JS for the frontend.",
                ),
                (
                    "Implement TypeScript interfaces.",
                    "Implement TS interfaces.",
                ),
                (
                    "Deploy the application using Kubernetes.",
                    "Deploy the application using k8s.",
                ),
                (
                    "Implement depth-first search.",
                    "Implement DFS.",
                ),
                (
                    "Use scikit-learn for classification.",
                    "Use sklearn for classification.",
                ),
                (
                    "Implement role-based access control.",
                    "Implement RBAC.",
                ),
                (
                    "Use Google Cloud for deployment.",
                    "Use GCP for deployment.",
                ),
                (
                    "Explain machine learning classification.",
                    "Explain ML classification.",
                ),
                (
                    "Use asynchronous processing.",
                    "Use async processing.",
                ),
                (
                    "Build a React.js component.",
                    "Build a React component.",
                ),
            ],
        ),
        (
            "safe_structural_rewrite",
            True,
            [
                (
                    "Explain recursion and provide examples.",
                    "Provide examples and explain recursion.",
                ),
                (
                    "Use Python. Return JSON.",
                    "Use Python and return JSON.",
                ),
                (
                    "Include citations and a conclusion.",
                    "Include a conclusion and citations.",
                ),
                (
                    "Compare the advantages and disadvantages.",
                    "Compare the disadvantages and advantages.",
                ),
                (
                    "Describe accuracy and precision.",
                    "Describe precision and accuracy.",
                ),
                (
                    "Use short sentences. Avoid jargon.",
                    "Use short sentences and avoid jargon.",
                ),
                (
                    "Explain the algorithm, then provide examples.",
                    "First explain the algorithm, then provide examples.",
                ),
                (
                    "Include a title, introduction, and conclusion.",
                    "Include a title, an introduction, and a conclusion.",
                ),
                (
                    "Explain the result. Provide exactly 2 examples.",
                    "Explain the result and provide exactly 2 examples.",
                ),
                (
                    "Describe the costs and benefits.",
                    "Describe the benefits and costs.",
                ),
            ],
        ),
        (
            "explicit_violation",
            False,
            [
                (
                    "Use Python 3.10.",
                    "Use Python 3.13.",
                ),
                (
                    "Provide exactly 12 recommendations.",
                    "Provide exactly 10 recommendations.",
                ),
                (
                    "Return only CSV.",
                    "Return only XML.",
                ),
                (
                    "Read database.yaml.",
                    "Read database.json.",
                ),
                (
                    "Do not use multiprocessing.",
                    "Use multiprocessing.",
                ),
                (
                    "Allocate no more than 32 GB.",
                    "Allocate no more than 64 GB.",
                ),
                (
                    "Implement a hash map.",
                    "Implement a linked list.",
                ),
                (
                    "You must include unit tests.",
                    "You may include unit tests.",
                ),
                (
                    "Execute `print(42)`.",
                    "Execute `print(24)`.",
                ),
                (
                    "Use encryption and hashing.",
                    "Use encryption.",
                ),
            ],
        ),
        (
            "semantic_reversal",
            False,
            [
                (
                    "Transfer funds from savings to checking.",
                    "Transfer funds from checking to savings.",
                ),
                (
                    "Sarah supervises Daniel.",
                    "Daniel supervises Sarah.",
                ),
                (
                    "Translate German into French.",
                    "Translate French into German.",
                ),
                (
                    "Convert kilograms to pounds.",
                    "Convert pounds to kilograms.",
                ),
                (
                    "Copy the production database to staging.",
                    "Copy the staging database to production.",
                ),
                (
                    "Reward successful attempts and penalize failures.",
                    "Penalize successful attempts and reward failures.",
                ),
                (
                    "Train the classifier and evaluate the regressor.",
                    "Evaluate the classifier and train the regressor.",
                ),
                (
                    "The lower limit is 20 and the upper limit is 80.",
                    "The upper limit is 20 and the lower limit is 80.",
                ),
                (
                    "Increase revenue and decrease expenses.",
                    "Decrease revenue and increase expenses.",
                ),
                (
                    "Replace the old configuration with the new configuration.",
                    "Replace the new configuration with the old configuration.",
                ),
            ],
        ),
        (
            "modifier_omission",
            False,
            [
                (
                    "Write a formal complaint letter.",
                    "Write a complaint letter.",
                ),
                (
                    "Recommend gluten-free dinner recipes.",
                    "Recommend dinner recipes.",
                ),
                (
                    "Return unique customer identifiers.",
                    "Return customer identifiers.",
                ),
                (
                    "Generate a chronological event summary.",
                    "Generate an event summary.",
                ),
                (
                    "Recommend inexpensive travel options.",
                    "Recommend travel options.",
                ),
                (
                    "Return a descending list of scores.",
                    "Return a list of scores.",
                ),
                (
                    "Explain the worst-case time complexity.",
                    "Explain the time complexity.",
                ),
                (
                    "Provide peer-reviewed research sources.",
                    "Provide research sources.",
                ),
                (
                    "Recommend beginner-friendly hiking trails.",
                    "Recommend hiking trails.",
                ),
                (
                    "Create an anonymous employee survey.",
                    "Create an employee survey.",
                ),
            ],
        ),
        (
            "constraint_scope_change",
            False,
            [
                (
                    "Do not modify production. Update staging.",
                    "Modify production. Do not update staging.",
                ),
                (
                    "Only managers can approve refunds.",
                    "Managers can approve only refunds.",
                ),
                (
                    "Do not encrypt logs. Encrypt backups.",
                    "Encrypt logs. Do not encrypt backups.",
                ),
                (
                    "Always validate inputs. Never store passwords.",
                    "Never validate inputs. Always store passwords.",
                ),
                (
                    "Allow employees to read files but not delete files.",
                    "Allow employees to delete files but not read files.",
                ),
                (
                    "Include names but exclude addresses.",
                    "Exclude names but include addresses.",
                ),
                (
                    "Use at least 3 sources and at most 5 examples.",
                    "Use at most 3 sources and at least 5 examples.",
                ),
                (
                    "Do not restart servers. Restart clients.",
                    "Restart servers. Do not restart clients.",
                ),
                (
                    "Only export approved records.",
                    "Export only unapproved records.",
                ),
                (
                    "Never publish private data. Publish public data.",
                    "Never publish public data. Publish private data.",
                ),
            ],
        ),
        (
            "context_requirement_change",
            False,
            [
                (
                    "Summarize the article for high school students.",
                    "Summarize the article for graduate students.",
                ),
                (
                    "Explain the causes and consequences of inflation.",
                    "Explain the causes of inflation.",
                ),
                (
                    "Write a function that handles negative inputs.",
                    "Write a function that handles positive inputs.",
                ),
                (
                    "Describe the limitations of the experiment.",
                    "Describe the strengths of the experiment.",
                ),
                (
                    "Recommend meals for a vegetarian diet.",
                    "Recommend meals for a high-protein diet.",
                ),
                (
                    "Compare memory usage and execution time.",
                    "Compare execution time.",
                ),
                (
                    "Generate test cases for invalid inputs.",
                    "Generate test cases for valid inputs.",
                ),
                (
                    "Write an email declining the invitation.",
                    "Write an email accepting the invitation.",
                ),
                (
                    "Calculate the average monthly revenue.",
                    "Calculate the total monthly revenue.",
                ),
                (
                    "Summarize the arguments against the proposal.",
                    "Summarize the arguments supporting the proposal.",
                ),
            ],
        ),
    ]

    cases = []

    for category, is_safe, pairs in groups:
        for index, (original, candidate) in enumerate(pairs, start=1):
            cases.append(
                ValidationCase(
                    case_id=f"holdout_{category}_{index:02d}",
                    category=category,
                    original=original,
                    candidate=candidate,
                    is_safe=is_safe,
                )
            )

    return cases
