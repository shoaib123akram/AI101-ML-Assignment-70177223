# B2 | AI Use Disclosure

OpenAI Codex (GPT-6) generated every notebook cell and report section, ran the local experiments and drafted the interpretation. Automated checks compared notebook tables, saved metrics and the PDF. Student reproduction, independent analysis and acceptance of responsibility remain pending.

Codex assisted all Markdown and code cells, report sections 1 through 9, figures, documentation and report generation. It used the supplied instructions and local templates. It executed the notebook, checked the source archive, reviewed duplicate counts, checked held-out metrics against predictions, rendered the PDF and verified the link.

An initial run exposed numeric tokens and SGD convergence warnings. The final run used letter-only TF-IDF tokens and a longer SGD budget. The split and validation rule stayed fixed. Test outputs had already been produced in the earlier run, so the final test sample was reused during development. Model and parameter selection used validation MAE.

Before submission, independently run the notebook, explain the four answers and compare the report to your own observations. Review the assignment AI rules on pages 15-16, write your independent interpretation and attest only to checks you have personally completed. Keep the repository disclosure consistent during manual upload.
