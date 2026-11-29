# Publication log redaction

`run.log` preserves the executed warning and summary, but two absolute paths
were sanitized for publication: the user's private Mac staging prefix became
`<staging>`, and PyTorch's CI build path became a library-level description.
No warning type, source line, metric, result, hash-linked code or gate was
changed. The raw log remains in the private Mac staging directory.
