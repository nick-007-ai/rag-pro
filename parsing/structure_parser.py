"""
Enterprise RAG System - Generic Structure Parser

处理非 Markdown 文档（PDF / TXT）的结构推断：
- 从 PDF 提取的文本推断标题层级（基于字体大小、加粗标记）
- 从 TXT 基于空行和缩进推断段落结构
- 统一输出 ParsedSection 格式
"""

import re
from typing import List, Optional, Dict
from langchain_core.documents import Document
from loguru import logger
from utils.logger import get_logger

_log = get_logger(__name__)


class StructureParser:
    """
    通用结构解析器

    用于处理 PDF/TXT 这类没有显式 Markdown 标记的文档：
    - 启发式检测标题行（全大写、数字编号、特定模式）
    - 按空行分 section
    - 尝试推断层级关系
    """

    # 常见的标题模式
    HEADING_PATTERNS = [
        re.compile(r'^(第[一二三四五六七八九十\d]+[章节部篇])\s+', re.MULTILINE),  # 中文章节
        re.compile(r'^(\d+(?:\.\d+)*)\s+(.+)$', re.MULTILINE),                 # 数字编号 1. 1.1 1.1.1
        re.compile(r'^(Chapter\s+\d+)', re.IGNORECASE),                          # Chapter N
        re.compile(r'^(Section\s+\d+)', re.IGNORECASE),                          # Section N
        re.compile(r'^([A-Z][A-Z\s]{3,})$', re.MULTILINE),                       # ALL CAPS HEADINGS
        re.compile(r'^([IVX]+\.)\s+', re.MULTILINE),                             # 罗马数字 I. II.
        re.compile(r'^([一二三四五六七八九十]+、)', re.MULTILINE),                   # 中文序号
    ]

    def parse_document(self, document: Document) -> List[Document]:
        """
        解析单个 Document，提取结构。
        输出带 section 元数据的 Document 列表。
        """
        text = document.page_content
        paragraphs = self._split_paragraphs(text)

        if len(paragraphs) <= 1:
            # 内容太短，作为一个 section 返回
            return [Document(
                page_content=text,
                metadata={
                    **document.metadata,
                    "section_id": "sec_0",
                    "title": "",
                    "full_title": document.metadata.get("filename", ""),
                    "level": 0,
                    "parent_id": "",
                },
            )]

        sections = []
        current_title = ""
        current_content: List[str] = []
        current_level = 0
        section_idx = 0

        for para in paragraphs:
            heading_info = self._detect_heading(para)
            if heading_info:
                # 保存前一个 section
                if current_content:
                    section_idx += 1
                    sections.append(self._make_document(
                        current_title, "\n".join(current_content),
                        current_level, section_idx, document.metadata,
                    ))

                current_title = heading_info["title"]
                current_level = heading_info["level"]
                current_content = [para]
            else:
                current_content.append(para)

        # 最后一个 section
        if current_content:
            section_idx += 1
            sections.append(self._make_document(
                current_title, "\n".join(current_content),
                current_level, section_idx, document.metadata,
            ))

        _log.debug(f"StructureParser: {len(sections)} sections from {len(paragraphs)} paragraphs")
        return sections

    def _split_paragraphs(self, text: str) -> List[str]:
        """按空行分段落"""
        parts = re.split(r'\n\s*\n', text)
        return [p.strip() for p in parts if p.strip()]

    def _detect_heading(self, paragraph: str) -> Optional[Dict]:
        """
        检测段落是否为标题。
        返回: {"title": str, "level": int} 或 None
        """
        lines = paragraph.strip().split("\n")
        first_line = lines[0].strip()

        # 短行 + 特殊格式 → 很可能是标题
        if len(first_line) > 100:
            return None

        # 数字编号检测
        m = re.match(r'^(\d+(?:\.\d+)*)\s+(.+)', first_line)
        if m:
            level = m.group(1).count('.') + 1
            return {"title": first_line, "level": min(level, 6)}

        # 中文章节
        m = re.match(r'^(第[一二三四五六七八九十\d]+[章节部篇])\s*(.*)', first_line)
        if m:
            return {"title": first_line, "level": 1}

        # ALL CAPS
        if len(first_line) < 80 and first_line == first_line.upper() and first_line.isascii():
            return {"title": first_line, "level": 2}

        # 中文序号
        if re.match(r'^[一二三四五六七八九十]+、', first_line):
            return {"title": first_line, "level": 2}

        return None

    def _make_document(
        self, title: str, content: str, level: int,
        section_idx: int, base_metadata: Dict,
    ) -> Document:
        return Document(
            page_content=content,
            metadata={
                **base_metadata,
                "section_id": f"sec_{section_idx}",
                "title": title,
                "full_title": title,
                "title_path": title,
                "level": level,
                "parent_id": "",
            },
        )
