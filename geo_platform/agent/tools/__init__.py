"""Tool modules of the book agent, one per group of chapters. Every module here is imported by
``core.load_all()``; a module registers its tools with ``@core.tool`` at import. Modules must not import
Streamlit, must not read or write files, and must not depend on one another except through geo_platform."""
