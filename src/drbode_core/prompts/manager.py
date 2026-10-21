from jinja2 import Environment, FileSystemLoader


class PromptManager:
    """
    Loads, caches, and renders Jinja2 prompt templates from a specified
    folder.
    """

    def __init__(self, template_folder: str = "prompts"):
        """
        Initializes the Jinja2 environment.

        Args:
            template_folder: The root directory where .j2 template files are stored.
        """
        self.env = Environment(
            loader=FileSystemLoader(template_folder),
            trim_blocks=True,
            lstrip_blocks=True,
        )

    def render(self, template_path: str, **context) -> str:
        """
        Renders a single-string prompt from a template file.

        Args:
            template_path: The relative path to the template file
            **context: The variables to render in the template

        Returns:
            The final, rendered prompt as a single string.
        """
        template = self.env.get_template(template_path)
        return template.render(**context)
