"""The whole built-in catalog supports request comparison on resume.

AI-Generated Code - GPT-6 (OpenAI)
"""

from sieval.core.tasks.meta import get_task_class, import_all_tasks, iter_task_metas


def test_all_builtins_declare_request_replay():
    import_all_tasks()
    classes = [get_task_class(meta.name) for meta in iter_task_metas()]
    builtins = [cls for cls in classes if cls.__module__.startswith("sieval.tasks.")]
    assert builtins
    assert [cls.__name__ for cls in builtins if not cls.replay_infer] == []
