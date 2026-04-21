from pathlib import Path                                                      # 处理跨平台路径
from pyshacl import validate                                                  # 调用 pySHACL 做验证


def resolve_project_paths() -> tuple[Path, Path, Path, Path]:                 # 统一解析项目内关键路径
    current_file = Path(__file__).resolve()                                   # 当前脚本：kg/validation/kg_validator.py
    project_root = current_file.parents[2]                                    # 回到项目根目录 Gen_AI_DES
    data_graph_path = project_root / "kg" / "models" / "cfs_line_graph.ttl"   # 数据图路径
    shapes_graph_path = project_root / "kg" / "validation" / "shapes.ttl"     # SHACL 约束文件路径
    ontology_graph_path = project_root / "kg" / "ontology" / "production_system_ontology.ttl"  # ontology 路径
    return project_root, data_graph_path, shapes_graph_path, ontology_graph_path


def ensure_file_exists(file_path: Path, description: str) -> None:            # 检查文件是否存在
    if not file_path.exists():
        raise FileNotFoundError(f"{description} not found: {file_path}")


def run_validation() -> tuple[bool, str, str]:                                # 执行 SHACL 验证并返回结果
    _, data_graph_path, shapes_graph_path, ontology_graph_path = resolve_project_paths()

    ensure_file_exists(data_graph_path, "Data graph")
    ensure_file_exists(shapes_graph_path, "SHACL shapes graph")
    ensure_file_exists(ontology_graph_path, "Ontology graph")

    conforms, results_graph, results_text = validate(
        data_graph=str(data_graph_path),                                       # 数据图
        shacl_graph=str(shapes_graph_path),                                    # SHACL 约束图
        ont_graph=str(ontology_graph_path),                                    # ontology 图：补齐 profile/class 语义
        inference="rdfs",                                                      # 使用 RDFS 推理，使 ontology 中的类层次与类型事实可用于验证
        abort_on_first=False,
        allow_infos=True,
        allow_warnings=True,
        meta_shacl=False,
        advanced=False,
        js=False,
        debug=False,
    )

    return conforms, str(results_graph), results_text


def main() -> None:                                                            # 命令行入口
    project_root, data_graph_path, shapes_graph_path, ontology_graph_path = resolve_project_paths()

    print("KG validation started.")
    print(f"Project root : {project_root}")
    print(f"Data graph   : {data_graph_path}")
    print(f"Shapes graph : {shapes_graph_path}")
    print(f"Ontology     : {ontology_graph_path}")
    print()

    conforms, _, results_text = run_validation()
    print(results_text)

    if not conforms:                                                           # 验证失败时返回非零退出码，更利于主流程/脚本集成
        raise SystemExit(1)


if __name__ == "__main__":
    main()