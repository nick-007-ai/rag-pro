"""
Enterprise RAG System - Markdown Structure Parser

核心功能：
1. 解析 Markdown 标题层级（H1-H6）
2. 构建 parent-child 结构树
3. 维护 title 层级拼接（如 "H1 > H2 > H3"）
4. 保证语义完整性（不跨层级切割）

设计理念：
- 不是简单的 split，而是构建文档结构树
- 每个 section 保留完整的层级路径
- parent_id 维护父子关系
"""

import re
import hashlib
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass, field

from langchain_core.documents import Document
from loguru import logger
from utils.logger import get_logger

_log = get_logger(__name__)


@dataclass
class ParsedSection:
    """
    解析后的文档 section

    保留完整结构信息：
    - title_path: (H1, H2, H3) 标题层级
    - parent_id: 父 section ID（构建结构树）
    - level: 标题级别 1-6
    """
    section_id: str                    # 唯一标识
    title: str                         # 当前标题文本
    title_path: Tuple[str, ...]        # 完整标题路径 如 ("Overview", "Architecture", "Milvus")
    level: int                         # 标题层级 1-6
    content: str                       # section 正文内容
    parent_id: Optional[str] = None    # 父 section ID
    children_ids: List[str] = field(default_factory=list)  # 子 section ID 列表
    start_line: int = 0
    end_line: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def full_title(self) -> str:
        """完整标题路径，如 "入门指南 > 安装 > Docker部署" """
        return " > ".join(self.title_path)

    def to_document(self) -> Document:
        """转换为 LangChain Document"""
        return Document(
            page_content=self.content,
            metadata={
                "section_id": self.section_id,
                "title": self.title,
                "full_title": self.full_title,
                "title_path": " > ".join(self.title_path),
                "level": self.level,
                "parent_id": self.parent_id or "",
                **(self.metadata or {}),
            },
        )

    def to_chunk_metadata(self) -> Dict[str, Any]:
        """生成用于 chunk 的元数据（继承结构信息）"""
        return {
            "section_id": self.section_id,
            "title": self.title,
            "full_title": self.full_title,
            "title_path": " > ".join(self.title_path),
            "level": self.level,
            "parent_id": self.parent_id or "",
        }


class MarkdownParser:
    """
    Markdown 结构解析器

    解析流程:
    1. 按行扫描，检测 # 标题
    2. 构建标题栈（维护层级关系）
    3. 遇到新标题时，关闭前一个 section
    4. 生成 ParsedSection 列表，维护 parent-child 关系

    示例：
    # A
    content A
    ## A.1
    content A.1
    ### A.1.i
    content A.1.i
    ## A.2
    content A.2
    # B
    content B

    结果：
    - A (level=1, parent=None)
      - A.1 (level=2, parent=A)
        - A.1.i (level=3, parent=A.1)
      - A.2 (level=2, parent=A)
    - B (level=1, parent=None)
    """

    HEADING_PATTERN = re.compile(r'^(#{1,6})\s+(.+)$', re.MULTILINE)

    def __init__(self):
        self._id_counter = 0

    def parse(self, markdown_text: str, base_metadata: Optional[Dict] = None) -> List[ParsedSection]:
        """
        解析 Markdown 文本为结构化 section 列表

        Args:
            markdown_text: Markdown 原始文本
            base_metadata: 基础元数据（从上层 Document 继承）

        Returns:
            List[ParsedSection]: 结构化的 section 列表
        """
        base_metadata = base_metadata or {}
        lines = markdown_text.split("\n")

        sections: List[ParsedSection] = []
        # 标题栈: [(level, title, section_id), ...]
        title_stack: List[Tuple[int, str, str]] = []
        current_lines: List[str] = []
        current_level: int = 0
        current_title: str = ""
        current_start_line: int = 0

        for line_no, line in enumerate(lines):
            match = self.HEADING_PATTERN.match(line)
            if match:
                # 关闭前一个 section
                if current_title or current_lines:
                    self._close_section(
                        sections, current_title, current_lines,
                        current_level, current_start_line, line_no - 1,
                        title_stack, base_metadata
                    )

                # 开始新 section
                level = len(match.group(1))  # # 的数量
                title = match.group(2).strip()
                current_level = level
                current_title = title
                current_lines = []
                current_start_line = line_no

                # 维护标题栈
                # 弹出所有层级 >= 当前层级的标题
                while title_stack and title_stack[-1][0] >= level:
                    title_stack.pop()
                title_stack.append((level, title, self._gen_id()))

            else:
                current_lines.append(line)

        # 关闭最后一个 section
        if current_title or current_lines:
            self._close_section(
                sections, current_title, current_lines,
                current_level, current_start_line, len(lines) - 1,
                title_stack, base_metadata
            )

        # 构建 parent-child 关系
        self._build_tree(sections)

        _log.info(f"MarkdownParser: {len(sections)} sections extracted")
        return sections

    def parse_document(self, document: Document) -> List[ParsedSection]:
        """
        解析 LangChain Document（Markdown 内容）

        用于 ingestion pipeline 中——先 load 再 parse。
        """
        return self.parse(
            markdown_text=document.page_content,
            base_metadata=document.metadata,
        )

    def parse_to_documents(self, markdown_text: str, base_metadata: Optional[Dict] = None) -> List[Document]:
        """
        解析并直接返回 LangChain Document 列表

        这是最常用的接口——输入 Markdown 文本，输出带结构元数据的 Document 列表。
        """
        sections = self.parse(markdown_text, base_metadata)
        documents = []
        for section in sections:
            doc = section.to_document()
            if base_metadata:
                doc.metadata.update(base_metadata)
            documents.append(doc)
        return documents

    # ─── Private ─────────────────────────────────────────────

    def _gen_id(self) -> str:
        self._id_counter += 1
        return hashlib.md5(f"sec_{self._id_counter}".encode()).hexdigest()[:10]

    def _close_section(
        self,
        sections: List[ParsedSection],
        title: str,
        lines: List[str],
        level: int,
        start_line: int,
        end_line: int,
        title_stack: List[Tuple[int, str, str]],
        base_metadata: Dict,
    ):
        """关闭当前 section 并加入列表"""
        content = "\n".join(lines).strip()
        if not content and not title:
            return

        # 构建 title_path
        title_path = tuple(t for _, t, _ in title_stack)

        # 确定 parent_id（栈中上一层的 section_id）
        parent_id = None
        if len(title_stack) >= 2:
            parent_id = title_stack[-2][2]

        section = ParsedSection(
            section_id=title_stack[-1][2] if title_stack else self._gen_id(),
            title=title,
            title_path=title_path,
            level=level,
            content=content,
            parent_id=parent_id,
            start_line=start_line,
            end_line=end_line,
            metadata=base_metadata,
        )
        sections.append(section)

    def _build_tree(self, sections: List[ParsedSection]):
        """构建 child 关系"""
        id_to_section = {s.section_id: s for s in sections}
        for section in sections:
            if section.parent_id and section.parent_id in id_to_section:
                parent = id_to_section[section.parent_id]
                if section.section_id not in parent.children_ids:
                    parent.children_ids.append(section.section_id)

    def get_section_tree(self, sections: List[ParsedSection]) -> Dict[str, Any]:
        """导出为树形结构（用于可视化/debug）"""
        id_to_section = {s.section_id: s for s in sections}
        roots = [s for s in sections if s.parent_id is None]

        def build_node(section: ParsedSection) -> Dict:
            return {
                "id": section.section_id,
                "title": section.title,
                "full_title": section.full_title,
                "level": section.level,
                "content_preview": section.content[:100] + "..." if len(section.content) > 100 else section.content,
                "children": [build_node(id_to_section[cid]) for cid in section.children_ids if cid in id_to_section],
            }

        return {
            "roots": [build_node(root) for root in roots],
            "total_sections": len(sections),
        }
