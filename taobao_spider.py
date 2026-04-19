import os
import random
import time
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright
from playwright_stealth import Stealth

from agent.graph.types import ShaixuanOutput
from agent.prompts.prompts import *
from agent.prompts.template import inject_prompt_template
from utils import create_openai_llm

# 配置信息
AUTH_FILE = 'taobao_auth.json'
SAVE_DIR = 'taobao_search_images'
llm = create_openai_llm()

# 反爬虫配置
MAX_PRODUCTS_PER_SESSION = 3  # 每次会话最多爬取商品数
MIN_SESSION_INTERVAL = 1800  # 会话间隔最少30分钟（秒）
MAX_SESSION_INTERVAL = 3600  # 会话间隔最多60分钟（秒）


def download_image(context, img_url, save_dir, index):
    """
    使用 Playwright 的 context.request 下载图片。
    这样可以继承当前浏览器上下文（Cookies / TLS 指纹），
    比直接 requests 更不容易触发异常下载风控。
    """
    if not img_url:
        return

    if img_url.startswith('//'):
        img_url = 'https:' + img_url

    try:
        response = context.request.get(
            img_url,
            headers={'Referer': 'https://item.taobao.com/'},
        )

        if response.ok:
            ext = os.path.splitext(urlparse(img_url).path)[1]
            if not ext or len(ext) > 5:
                ext = '.jpg'

            if isinstance(index, int):
                filename = f'detail_img_{index:03d}{ext}'
            else:
                filename = f'{index}{ext}'

            filepath = os.path.join(save_dir, filename)
            with open(filepath, 'wb') as f:
                f.write(response.body())

            print(f'    [成功] 下载: {filename}')
        else:
            print(f'    [失败] 状态码异常: {response.status}')
    except Exception as e:
        print(f'    [失败] 图片下载报错: {e}')


def simulate_human_reading(page):
    """模拟真实用户阅读行为"""
    actions = [
        # 随机滚动
        lambda: page.mouse.wheel(0, random.randint(200, 500)),
        # 随机向上滚动（模拟回看）
        lambda: page.mouse.wheel(0, random.randint(-300, -100)),
        # 随机移动鼠标
        lambda: page.mouse.move(random.randint(100, 1200), random.randint(100, 700)),
        # 短暂停留
        lambda: time.sleep(random.uniform(1.5, 3.5)),
        # 长时间停留（模拟仔细阅读）
        lambda: time.sleep(random.uniform(4.0, 7.0)),
    ]

    # 执行3-6个随机动作
    for _ in range(random.randint(3, 6)):
        random.choice(actions)()


def simulate_browsing_before_search(page):
    """搜索前模拟正常浏览行为"""
    print('=> 模拟正常用户浏览首页...')

    # 随机浏览首页推荐商品
    try:
        # 滚动浏览首页
        for _ in range(random.randint(2, 4)):
            page.mouse.wheel(0, random.randint(300, 600))
            time.sleep(random.uniform(1.5, 3.0))
            page.mouse.move(random.randint(100, 1200), random.randint(100, 700))

        # 有30%概率点击一个推荐商品（但不进入详情页）
        if random.random() < 0.3:
            try:
                items = page.query_selector_all('a[href*="item.taobao.com"]')
                if items and len(items) > 3:
                    random_item = random.choice(items[:10])
                    # 只是hover，不点击
                    random_item.hover()
                    time.sleep(random.uniform(1.0, 2.0))
            except Exception:
                pass
    except Exception:
        pass


def scrape_review_images(context, page, review_dir, target_count=40):
    print('\n=> 准备抓取【用户评价】图片...')

    try:
        expand_button = page.locator('text="查看全部评价"').first
        if expand_button.is_visible(timeout=3000):
            print('=> 发现【查看全部评价】按钮，正在点击展开...')
            time.sleep(random.uniform(1.5, 3.0))  # 增加延迟
            expand_button.click()
            time.sleep(random.uniform(3.0, 5.0))  # 增加延迟
    except Exception:
        print('=> 未发现可点击的展开按钮，尝试直接抓取。')

    downloaded_count = 0
    seen_urls = set()

    print('=> 正在滚动浏览评价列表...')
    for i in range(30):
        # 每隔几次滚动，模拟用户停下来阅读
        if i % 5 == 0:
            simulate_human_reading(page)

        try:
            comment_blocks = page.locator('div[class*="Comment--"]').all()
            if comment_blocks:
                last_comment = comment_blocks[-1]
                last_comment.evaluate('(el) => el.scrollIntoView({ behavior: "smooth", block: "end" })')
            else:
                direction = 1 if random.random() > 0.15 else -0.5
                page.mouse.wheel(0, random.randint(800, 1500) * direction)
        except Exception:
            pass

        time.sleep(random.uniform(3.0, 5.5))  # 增加延迟

        review_images = page.query_selector_all('div[class*="Comment--"] div[class*="album--"] img')
        for img in review_images:
            if downloaded_count >= target_count:
                break

            src = img.get_attribute('src') or img.get_attribute('data-src')
            if not src:
                continue

            high_res_src = src
            if '.jpg_' in high_res_src:
                high_res_src = high_res_src.split('.jpg_')[0] + '.jpg'
            elif '.png_' in high_res_src:
                high_res_src = high_res_src.split('.png_')[0] + '.png'

            if high_res_src.startswith('//'):
                high_res_src = 'https:' + high_res_src

            if high_res_src not in seen_urls:
                seen_urls.add(high_res_src)
                downloaded_count += 1
                download_image(context, high_res_src, review_dir, f'review_raw_{downloaded_count:03d}')
                # 下载图片后随机延迟
                time.sleep(random.uniform(0.5, 1.5))

        if downloaded_count >= target_count:
            break

    print(f'[完成] 评价图片抓取完毕，共下载 {downloaded_count} 张候选图，目录: {review_dir}')


def scrape_detail_page(context, page, save_directory):
    print(f'\n=> 开始处理详情页: {page.title()}')

    # 模拟真实用户先浏览商品信息
    simulate_human_reading(page)

    try:
        tab = page.locator('text="图文详情"').first
        if tab.is_visible(timeout=3000):
            time.sleep(random.uniform(1.0, 2.5))  # 点击前停顿
            tab.click()
            time.sleep(random.uniform(2.5, 4.0))  # 增加延迟
    except Exception:
        pass

    print('=> 正在模拟人工向下滚动浏览详情页...')
    for i in range(15):
        direction = 1 if random.random() > 0.1 else -0.3
        page.mouse.wheel(0, random.randint(500, 900) * direction)
        page.mouse.move(random.randint(100, 800), random.randint(100, 600))

        # 每隔几次滚动，停留更久（模拟仔细阅读）
        if i % 4 == 0:
            time.sleep(random.uniform(3.0, 5.0))
        else:
            time.sleep(random.uniform(1.5, 3.5))

    print('=> 开始提取详情图...')
    image_elements = page.query_selector_all('div#description img, div#J_DivItemDesc img, div.desc-root img')

    valid_count = 0
    for element in image_elements:
        img_src = element.get_attribute('data-src') or element.get_attribute('src')
        if not img_src:
            continue

        if img_src.endswith('.gif') or '.gif_' in img_src or 'spaceball' in img_src:
            continue

        valid_count += 1
        download_image(context, img_src, save_directory, valid_count)
        # 下载图片后随机延迟
        time.sleep(random.uniform(0.3, 1.0))

    print(f'[完成] 详情页抓取完毕，共成功下载 {valid_count} 张有效详情图。\n')


def process_single_product(context, keyword):
    safe_keyword = keyword.replace(' ', '_').replace('/', '_').replace('\\', '_').replace(':', '_')
    detail_dir = os.path.join(SAVE_DIR, safe_keyword, 'detail_image')
    review_dir = os.path.join(SAVE_DIR, safe_keyword, 'reviews')
    os.makedirs(detail_dir, exist_ok=True)
    os.makedirs(review_dir, exist_ok=True)

    search_page = context.new_page()

    try:
        print(f'=> 正在模拟人工搜索: {keyword}')
        search_page.goto('https://www.taobao.com')
        search_page.wait_for_load_state('domcontentloaded')
        time.sleep(random.uniform(3.0, 5.0))  # 增加首页加载等待时间

        # 搜索前模拟正常浏览
        simulate_browsing_before_search(search_page)

        search_box = search_page.locator('input[id="q"]')
        search_box.click()
        time.sleep(random.uniform(0.5, 1.0))  # 点击后停顿
        search_box.fill('')

        # 模拟人工逐字输入，速度更随机
        for i, char in enumerate(keyword):
            search_box.type(char, delay=random.randint(80, 200))
            # 偶尔停顿（模拟思考）
            if i > 0 and random.random() < 0.2:
                time.sleep(random.uniform(0.3, 0.8))

        time.sleep(random.uniform(1.0, 2.5))  # 输入完成后停顿

        print('  --> 点击搜索按钮，等待新页面打开...')
        search_button = search_page.locator('button:has-text("搜索"), button[class*="btn-search"]')

        # 监听新页面打开（淘宝搜索会打开新标签页）
        try:
            with context.expect_page(timeout=10000) as new_page_info:
                if search_button.is_visible():
                    search_button.first.click()
                else:
                    search_page.keyboard.press('Enter')

            # 获取新打开的搜索结果页
            result_page = new_page_info.value
            print(f'  --> 搜索结果在新标签页打开: {result_page.url}')

            # 关闭原来的首页，使用新的搜索结果页
            search_page.close()
            search_page = result_page

        except Exception as e:
            print(f'  --> 未检测到新页面打开，可能是当前页面跳转: {e}')
            # 如果没有新页面，说明是当前页面跳转
            try:
                search_page.wait_for_url(lambda url: 's.taobao.com' in url or 'search' in url, timeout=5000)
            except Exception:
                pass

        print('  --> 等待搜索结果异步渲染...')
        try:
            search_page.wait_for_selector(
                'div[class*="doubleCard--"], div[class*="Card--"], div[class*="itemWrapper--"], center',
                timeout=15000,
            )
        except Exception:
            print('  --> 页面加载商品超时，可能是网络慢或被风控拦截。')

        time.sleep(random.uniform(2.5, 4.5))

        # 打印当前页面 URL，确认是否跳转到搜索结果页
        current_url = search_page.url
        print(f'  --> 当前页面 URL: {current_url}')

        # 截图1：搜索后的原始页面（可能有弹窗）
        screenshot_1 = f'debug_1_search_raw_{safe_keyword}.png'
        search_page.screenshot(path=screenshot_1)
        print(f'  --> 截图保存: {screenshot_1}')

        # 关闭可能出现的弹窗（满意度调查、广告等）
        print('=> 检测并关闭弹窗...')
        popup_closed = False
        try:
            # 常见的关闭按钮选择器
            close_selectors = [
                'div[class*="dialog"] button[class*="close"]',
                'div[class*="modal"] button[class*="close"]',
                'div[class*="popup"] button[class*="close"]',
                'button:has-text("关闭")',
                'button:has-text("取消")',
                'div[class*="close-btn"]',
                'span[class*="close"]',
                '.sufei-dialog-close',
                '.next-dialog-close',
            ]

            for selector in close_selectors:
                try:
                    close_btn = search_page.locator(selector).first
                    if close_btn.is_visible(timeout=1000):
                        print(f'  --> 发现弹窗，正在关闭（选择器: {selector}）...')
                        close_btn.click()
                        time.sleep(random.uniform(0.5, 1.0))
                        popup_closed = True
                        break
                except Exception:
                    continue
        except Exception:
            pass

        # 按 ESC 键关闭可能的弹窗
        try:
            search_page.keyboard.press('Escape')
            time.sleep(0.5)
        except Exception:
            pass

        # 截图2：关闭弹窗后的页面
        if popup_closed:
            screenshot_2 = f'debug_2_popup_closed_{safe_keyword}.png'
            search_page.screenshot(path=screenshot_2)
            print(f'  --> 截图保存: {screenshot_2}')

        # 模拟浏览搜索结果
        print('=> 模拟浏览搜索结果...')
        for _ in range(random.randint(2, 4)):
            search_page.mouse.wheel(0, random.randint(300, 600))
            time.sleep(random.uniform(1.5, 3.0))

        # 截图3：滚动后的页面
        screenshot_3 = f'debug_3_after_scroll_{safe_keyword}.png'
        search_page.screenshot(path=screenshot_3)
        print(f'  --> 截图保存: {screenshot_3}')

        # 再次确认页面 URL 和标题
        print(f'  --> 当前页面标题: {search_page.title()}')
        print(f'  --> 当前页面 URL: {search_page.url}')

        # 尝试等待商品卡片完全加载
        print('=> 等待商品卡片完全加载...')
        try:
            search_page.wait_for_function(
                """
                () => {
                    const cards = document.querySelectorAll('div[class*="doubleCard--"], div[class*="Card--"]');
                    return cards.length > 0;
                }
                """,
                timeout=10000
            )
            print('  --> 商品卡片已加载')
        except Exception:
            print('  --> 等待商品卡片超时')

        product_cards = search_page.query_selector_all(
            'div[class*="doubleCard--"], div[class*="Card--"], div[class*="itemWrapper--"], div[class*="search-card-item"]'
        )

        print(f'发现 {len(product_cards)} 个商品卡片')
        if not product_cards:
            print(f'=> 未找到商品卡片。请检查截图文件。')
            return

        matched_element = None
        checked_count = 0
        for i, card in enumerate(product_cards):
            # 每检查几个商品，模拟停顿
            if i > 0 and i % 3 == 0:
                time.sleep(random.uniform(1.0, 2.5))

            # 提取标题，优先从 title 属性获取
            title_element = card.query_selector('div[class*="title--"], a[class*="title--"]')
            if not title_element:
                print(f'  [卡片 {i+1}] 未找到标题元素')
                continue

            title_text = title_element.get_attribute('title') or title_element.inner_text()
            if not title_text:
                print(f'  [卡片 {i+1}] 标题为空')
                continue

            # 过滤掉明显不是商品的内容
            title_text = title_text.strip()
            print(f'  [卡片 {i+1}] 提取到标题: {title_text[:50]}...')

            if len(title_text) < 5:  # 标题太短
                print(f'  [卡片 {i+1}] 标题太短，跳过')
                continue
            if any(kw in title_text for kw in ['满意', '推荐', '调查', '问卷', '反馈']):
                print(f'  [卡片 {i+1}] 包含非商品关键词，跳过')
                continue

            checked_count += 1
            print(f'  [卡片 {i+1}] 正在让 LLM 鉴定...')
            dic = {'target_product': keyword, 'candidate_title': title_text}
            prompt = inject_prompt_template(shaixuan_prompt, dic)
            response = llm.with_structured_output(ShaixuanOutput).invoke(prompt)

            print(f'  [卡片 {i+1}] LLM 判断结果: {response.decision}')
            if response.decision == 'True':
                matched_element = card
                print(f'=> 成功找到匹配商品: {title_text[:50]}')
                break

        if not matched_element:
            print(f'=> 在当前页面未找到匹配商品: {keyword}')
            print(f'=> 共检查了 {checked_count} 个有效商品卡片')
            return

        # 点击前模拟hover
        matched_element.hover()
        time.sleep(random.uniform(1.0, 2.0))

        with context.expect_page() as new_page_info:
            matched_element.click(position={'x': random.randint(10, 50), 'y': random.randint(10, 50)})

        detail_page = new_page_info.value
        detail_page.wait_for_load_state('domcontentloaded')
        time.sleep(random.uniform(3.0, 5.0))  # 增加详情页加载等待时间

        # 截图4：详情页加载完成
        screenshot_4 = f'debug_4_detail_page_{safe_keyword}.png'
        detail_page.screenshot(path=screenshot_4)
        print(f'  --> 截图保存: {screenshot_4}')

        scrape_detail_page(context, detail_page, detail_dir)

        # 有50%概率也抓取评价图片（模拟真实用户行为）
        if random.random() < 0.5:
            print('=> 决定抓取评价图片...')

            # 截图5：抓取评价前
            screenshot_5 = f'debug_5_before_reviews_{safe_keyword}.png'
            detail_page.screenshot(path=screenshot_5)
            print(f'  --> 截图保存: {screenshot_5}')

            scrape_review_images(context, detail_page, review_dir, target_count=20)  # 减少抓取数量
        else:
            print('=> 跳过评价图片抓取（模拟真实用户）')

        detail_page.close()

    except Exception as e:
        print(f"处理商品 '{keyword}' 时出错: {e}")
    finally:
        search_page.close()


def main():
    from data import product_names

    print(f'总共需要爬取 {len(product_names)} 个商品')
    print(f'策略：每次会话最多爬取 {MAX_PRODUCTS_PER_SESSION} 个商品')
    print(f'会话间隔：{MIN_SESSION_INTERVAL // 60}-{MAX_SESSION_INTERVAL // 60} 分钟\n')

    # 分批处理商品
    total_products = len(product_names)
    current_index = 0

    while current_index < total_products:
        batch_end = min(current_index + MAX_PRODUCTS_PER_SESSION, total_products)
        batch = product_names[current_index:batch_end]

        print(f'\n{"=" * 60}')
        print(f'开始新会话：处理第 {current_index + 1}-{batch_end} 个商品')
        print(f'{"=" * 60}\n')

        with Stealth().use_sync(sync_playwright()) as p:
            # 随机选择浏览器窗口大小（模拟不同设备）
            viewports = [
                {'width': 1366, 'height': 768},
                {'width': 1920, 'height': 1080},
                {'width': 1440, 'height': 900},
                {'width': 1536, 'height': 864},
            ]
            viewport = random.choice(viewports)

            # 随机选择 User-Agent
            user_agents = [
                'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36',
                'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36',
                'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            ]
            user_agent = random.choice(user_agents)

            browser = p.chromium.launch(
                headless=False,
                args=[
                    '--disable-blink-features=AutomationControlled',
                    '--disable-infobars',
                    '--disable-dev-shm-usage',
                    '--no-sandbox',
                    f'--window-size={viewport["width"]},{viewport["height"]}',
                ],
            )

            context_options = {
                'viewport': viewport,
                'user_agent': user_agent,
                'locale': 'zh-CN',
                'timezone_id': 'Asia/Shanghai',
            }
            if os.path.exists(AUTH_FILE):
                context_options['storage_state'] = AUTH_FILE

            context = browser.new_context(**context_options)

            # 添加额外的反检测脚本
            context.add_init_script("""
                Object.defineProperty(navigator, 'webdriver', {
                    get: () => undefined
                });
                Object.defineProperty(navigator, 'plugins', {
                    get: () => [1, 2, 3, 4, 5]
                });
                Object.defineProperty(navigator, 'languages', {
                    get: () => ['zh-CN', 'zh', 'en']
                });
            """)

            login_page = context.new_page()
            login_page.goto('https://www.taobao.com')
            login_page.wait_for_load_state('domcontentloaded')
            time.sleep(random.uniform(2.5, 4.0))

            if 'login' in login_page.url or login_page.locator('text=亲，请登录').is_visible():
                print('\n当前未登录或登录已失效，请在 60 秒内扫码登录...')
                try:
                    login_page.wait_for_url(lambda url: 'login' not in url, timeout=60000)
                    time.sleep(5)
                    context.storage_state(path=AUTH_FILE)
                    print('=> 扫码成功，登录状态已保存。')
                except Exception:
                    print('登录超时或失败，程序退出。')
                    login_page.close()
                    browser.close()
                    return
            else:
                print('=> 登录状态有效。')
                context.storage_state(path=AUTH_FILE)

            login_page.close()

            # 处理当前批次的商品
            for i, item in enumerate(batch):
                print(f'\n[{current_index + i + 1}/{total_products}] 处理商品: {item}')
                process_single_product(context, item)

                # 如果不是批次中的最后一个商品，添加商品间延迟
                if i < len(batch) - 1:
                    sleep_time = random.uniform(180, 300)  # 3-5分钟
                    print(f'休息 {sleep_time:.1f} 秒后继续下一个商品...')
                    time.sleep(sleep_time)

            browser.close()

        current_index = batch_end

        # 如果还有更多商品，等待更长时间再开始下一个会话
        if current_index < total_products:
            session_interval = random.uniform(MIN_SESSION_INTERVAL, MAX_SESSION_INTERVAL)
            print(f'\n{"=" * 60}')
            print(f'本次会话完成！')
            print(f'等待 {session_interval / 60:.1f} 分钟后开始下一个会话...')
            print(f'剩余 {total_products - current_index} 个商品待处理')
            print(f'{"=" * 60}\n')
            time.sleep(session_interval)

    print('\n所有商品处理完成！')


if __name__ == '__main__':
    main()
