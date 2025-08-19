import asyncio
import json
from typing import Optional

from browser_use import Browser as BrowserUseBrowser
from browser_use import BrowserConfig
from browser_use.browser.context import BrowserContext
from browser_use.dom.service import DomService
from pydantic import Field, field_validator
from pydantic_core.core_schema import ValidationInfo

from app.tool.base import BaseTool
from app.tool.tool_result import ToolResult


_BROWSER_DESCRIPTION = """
Interact with a web browser to perform various actions such as navigation, element interaction,
content extraction, and tab management. Supported actions include:
- 'navigate': Go to a specific URL
- 'click': Click an element by index
- 'input_text': Input text into an element
- 'screenshot': Capture a screenshot
- 'get_html': Get page HTML content
- 'execute_js': Execute JavaScript code
- 'scroll': Scroll the page
- 'switch_tab': Switch to a specific tab
- 'new_tab': Open a new tab
- 'close_tab': Close the current tab
- 'refresh': Refresh the current page
"""


class BrowserUseTool(BaseTool):
    """
    浏览器工具类，用于执行各种浏览器操作，如导航、元素交互、内容提取和标签页管理
    """
    name: str = "browser_use"
    description: str = _BROWSER_DESCRIPTION
    # 定义工具的参数结构，包括所有支持的操作和它们的参数
    parameters: dict = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": [
                    "navigate",
                    "click",
                    "input_text",
                    "screenshot",
                    "get_html",
                    "execute_js",
                    "scroll",
                    "switch_tab",
                    "new_tab",
                    "close_tab",
                    "refresh",
                ],
                "description": "The browser action to perform",
            },
            "url": {
                "type": "string",
                "description": "URL for 'navigate' or 'new_tab' actions",
            },
            "index": {
                "type": "integer",
                "description": "Element index for 'click' or 'input_text' actions",
            },
            "text": {"type": "string", "description": "Text for 'input_text' action"},
            "script": {
                "type": "string",
                "description": "JavaScript code for 'execute_js' action",
            },
            "scroll_amount": {
                "type": "integer",
                "description": "Pixels to scroll (positive for down, negative for up) for 'scroll' action",
            },
            "tab_id": {
                "type": "integer",
                "description": "Tab ID for 'switch_tab' action",
            },
        },
        "required": ["action"],
        "dependencies": {
            "navigate": ["url"],
            "click": ["index"],
            "input_text": ["index", "text"],
            "execute_js": ["script"],
            "switch_tab": ["tab_id"],
            "new_tab": ["url"],
            "scroll": ["scroll_amount"],
        },
    }

    # 用于同步访问的锁
    lock: asyncio.Lock = Field(default_factory=asyncio.Lock)
    # 浏览器实例
    browser: Optional[BrowserUseBrowser] = Field(default=None, exclude=True)
    # 浏览器上下文
    context: Optional[BrowserContext] = Field(default=None, exclude=True)
    # DOM服务实例
    dom_service: Optional[DomService] = Field(default=None, exclude=True)

    @field_validator("parameters", mode="before")
    def validate_parameters(cls, v: dict, info: ValidationInfo) -> dict:
        """
        验证参数是否有效
        Args:
            v: 参数字典
            info: 验证信息
        Returns:
            验证后的参数字典
        Raises:
            ValueError: 如果参数为空
        """
        if not v:
            raise ValueError("Parameters cannot be empty")
        return v

    async def _ensure_browser_initialized(self) -> BrowserContext:
        """
        确保浏览器和上下文已初始化
        Returns:
            初始化后的浏览器上下文
        """
        if self.browser is None:
            # 创建新的浏览器实例，设置为非无头模式
            self.browser = BrowserUseBrowser(BrowserConfig(headless=False))
        if self.context is None:
            # 创建新的浏览器上下文和DOM服务
            self.context = await self.browser.new_context()
            self.dom_service = DomService(await self.context.get_current_page())
        return self.context

    async def execute(
        self,
        action: str,
        url: Optional[str] = None,
        index: Optional[int] = None,
        text: Optional[str] = None,
        script: Optional[str] = None,
        scroll_amount: Optional[int] = None,
        tab_id: Optional[int] = None,
        **kwargs,
    ) -> ToolResult:
        """
        执行指定的浏览器操作

        Args:
            action: 要执行的浏览器操作
            url: 导航或新标签页的URL
            index: 点击或输入操作的元素索引
            text: 输入操作的文本
            script: 要执行的JavaScript代码
            scroll_amount: 滚动操作的像素数
            tab_id: 切换标签页的标签ID
            **kwargs: 其他参数

        Returns:
            包含操作输出或错误的ToolResult
        """
        async with self.lock:
            try:
                # 确保浏览器已初始化
                context = await self._ensure_browser_initialized()

                if action == "navigate":
                    # 导航到指定URL
                    if not url:
                        return ToolResult(error="URL is required for 'navigate' action")
                    await context.navigate_to(url)
                    return ToolResult(output=f"Navigated to {url}")

                elif action == "click":
                    # 点击指定索引的元素
                    if index is None:
                        return ToolResult(error="Index is required for 'click' action")
                    element = await context.get_dom_element_by_index(index)
                    if not element:
                        return ToolResult(error=f"Element with index {index} not found")
                    download_path = await context._click_element_node(element)
                    output = f"Clicked element at index {index}"
                    if download_path:
                        output += f" - Downloaded file to {download_path}"
                    return ToolResult(output=output)

                elif action == "input_text":
                    # 在指定元素中输入文本
                    if index is None or not text:
                        return ToolResult(
                            error="Index and text are required for 'input_text' action"
                        )
                    element = await context.get_dom_element_by_index(index)
                    if not element:
                        return ToolResult(error=f"Element with index {index} not found")
                    await context._input_text_element_node(element, text)
                    return ToolResult(
                        output=f"Input '{text}' into element at index {index}"
                    )

                elif action == "screenshot":
                    # 捕获页面截图
                    screenshot = await context.take_screenshot(full_page=True)
                    return ToolResult(
                        output=f"Screenshot captured (base64 length: {len(screenshot)})",
                        system=screenshot,
                    )

                elif action == "get_html":
                    # 获取页面HTML内容
                    html = await context.get_page_html()
                    truncated = html[:2000] + "..." if len(html) > 2000 else html
                    return ToolResult(output=truncated)

                elif action == "execute_js":
                    # 执行JavaScript代码
                    if not script:
                        return ToolResult(
                            error="Script is required for 'execute_js' action"
                        )
                    result = await context.execute_javascript(script)
                    return ToolResult(output=str(result))

                elif action == "scroll":
                    # 滚动页面
                    if scroll_amount is None:
                        return ToolResult(
                            error="Scroll amount is required for 'scroll' action"
                        )
                    await context.execute_javascript(
                        f"window.scrollBy(0, {scroll_amount});"
                    )
                    direction = "down" if scroll_amount > 0 else "up"
                    return ToolResult(
                        output=f"Scrolled {direction} by {abs(scroll_amount)} pixels"
                    )

                elif action == "switch_tab":
                    # 切换到指定标签页
                    if tab_id is None:
                        return ToolResult(
                            error="Tab ID is required for 'switch_tab' action"
                        )
                    await context.switch_to_tab(tab_id)
                    return ToolResult(output=f"Switched to tab {tab_id}")

                elif action == "new_tab":
                    # 打开新标签页
                    if not url:
                        return ToolResult(error="URL is required for 'new_tab' action")
                    await context.create_new_tab(url)
                    return ToolResult(output=f"Opened new tab with URL {url}")

                elif action == "close_tab":
                    # 关闭当前标签页
                    await context.close_current_tab()
                    return ToolResult(output="Closed current tab")

                elif action == "refresh":
                    # 刷新当前页面
                    await context.refresh_page()
                    return ToolResult(output="Refreshed current page")

                else:
                    return ToolResult(error=f"Unknown action: {action}")

            except Exception as e:
                return ToolResult(error=f"Browser action '{action}' failed: {str(e)}")

    async def get_current_state(self) -> ToolResult:
        """
        获取当前浏览器状态
        Returns:
            包含浏览器状态信息的ToolResult
        """
        async with self.lock:
            try:
                context = await self._ensure_browser_initialized()
                state = await context.get_state()
                # 构建状态信息字典
                state_info = {
                    "url": state.url,
                    "title": state.title,
                    "tabs": [tab.model_dump() for tab in state.tabs],
                    "interactive_elements": state.element_tree.clickable_elements_to_string(),
                }
                return ToolResult(output=json.dumps(state_info))
            except Exception as e:
                return ToolResult(error=f"Failed to get browser state: {str(e)}")

    async def cleanup(self):
        """
        清理浏览器资源
        - 关闭浏览器上下文
        - 关闭浏览器实例
        """
        async with self.lock:
            try:
                if self.context is not None:
                    await self.context.close()
                    self.context = None
                    self.dom_service = None
                if self.browser is not None:
                    await self.browser.close()
                    self.browser = None
            except Exception as e:
                print(f"Error during cleanup: {str(e)}")

    def __del__(self):
        """
        析构函数：确保在对象销毁时清理资源
        - 尝试使用asyncio.run运行清理
        - 如果失败，创建新的事件循环来运行清理
        """
        if self.browser is not None or self.context is not None:
            try:
                # 检查是否在事件循环中
                try:
                    loop = asyncio.get_event_loop()
                except RuntimeError:
                    loop = None

                if loop and loop.is_running():
                    # 如果事件循环正在运行，创建任务
                    loop.create_task(self.cleanup())
                else:
                    # 如果不在事件循环中，创建新的循环
                    try:
                        asyncio.run(self.cleanup())
                    except RuntimeError:
                        loop = asyncio.new_event_loop()
                        asyncio.set_event_loop(loop)
                        try:
                            loop.run_until_complete(self.cleanup())
                        finally:
                            loop.close()
            except Exception as e:
                print(f"Error in __del__: {str(e)}")