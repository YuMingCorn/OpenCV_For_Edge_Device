# Bug 清單與 property test

這份清單列出專案修過的 bug，以及每個 bug 對應的 property test。property test 放在 `tests/test_bug_props.c`。每個測試用固定種子產生大量隨機輸入，再和測試內的參考實作比對。測試名稱帶有修正 commit 的雜湊。

「突變」欄記錄驗證方式：把修正改回錯誤的版本，確認測試會失敗。

## 已在 main 上、已轉成 property test

| 修正 commit | bug | property test | 突變結果 |
|---|---|---|---|
| c03d6a3 | `fast_malloc` 的 size 加上表頭後溢位，拿到很小的區塊卻回傳非 NULL | `test_c03d6a3_fast_malloc_never_wraps`：接近 `SIZE_MAX` 的大小一律回傳 NULL；小的大小一律 16 位元組對齊且可寫 | 移除檢查後失敗 |
| c03d6a3、2174249 | `mat_init`、`mat_create` 對溢位的尺寸沒有拒絕 | `test_2174249_mat_init_accepts_exactly_fitting_sizes`：16 種型別（到 CV_64FC4）接受與否都和以除法判斷的參考完全一致，`step` 正確，少 1 位元組就拒絕 | 移除 `cols * cn` 檢查或 `rows * row_bytes` 檢查後都失敗 |
| 2174249 | `alloc_mat_synthetic` 的 `j * 255` 在 j > 8,421,504 時 int32 溢位 | `test_2174249_synthetic_pixel_monotone`：任意尺寸下起點為 0、終點為 255、沿軸不遞減，且等於 64 位元的精確值 | 改回 int32 後失敗 |
| 038e17a、fd28dce | `convert_scale` 在 16 位元 int 上溢位；同值時進位方向錯（應為五成雙） | `test_fd28dce_convert_scale_exact`：文件範圍內任意 alpha、beta，每個輸入都等於精確有理數值五成雙後飽和 | 改成四捨五入後失敗 |
| 038e17a、fd28dce | `convert_scale_abs` 同上 | `test_fd28dce_convert_scale_abs_exact` | 改成四捨五入後失敗 |
| 29b028d | 暫存大小直接相乘，溢位後配置過小的緩衝區 | `test_29b028d_checked_size_helpers`：`improc_mul_size`、`improc_add_size` 只在精確結果放得下時成功，失敗時不改 `*out` | 拿掉乘法或加法檢查都會失敗 |
| 29b028d | 某次配置失敗時，運算 ASSERT 前沒有釋放其他暫存，返回型的 assert handler 會漏記憶體 | `test_29b028d_alloc_failure_never_leaks`：隨機尺寸、核心大小、9 種運算，讓第 k 次配置失敗，都只 ASSERT 一次且沒有殘留區塊 | 拿掉 `improc_scratch_check` 的釋放後失敗 |
| fd28dce | INTER_AREA 縮小用四捨五入，OpenCV 是五成雙（剛好 2×2 縮小時才四捨五入） | `test_fd28dce_area_downscale_exact`：隨機尺寸與內容，每個輸出都等於精確的面積平均值，並以相同規則進位 | 改成四捨五入後失敗 |
| fd28dce | INTER_LINEAR 的來源座標用精確有理數，OpenCV 先捨入成 float32 | `test_fd28dce_linear_coords_match_float32`：長度到 5000 的任意座標都和 float32 計算一致，兩個 Q11 權重相加在 2047～2049 之間 | 改成截斷後失敗 |

c03d6a3 當時只有 `mat_create`（`mat_init` 是之後才加的），所以那次修正只涵蓋 `mat_create`；`mat_init` 的溢位檢查與測試來自 2174249。

`rows * row_bytes` 檢查只有在像素夠大時才會在 64 位元主機上觸發：CV_64FC4 一列最多約 2^34 位元組，乘上接近 `INT_MAX` 的列數就超過 2^64。因此測試的型別清單要包含 CV_64F。

## 修正不在 main 上（等待合併）

下列修正在 4b237f8、86f727c（PR #53、#54）裡。PR #59 把 #53 整個 revert，所以 main 上目前沒有這些修正。它們的 property test 在 main 上會失敗，因此沒有放進這個分支。

| bug | 修正 commit | 可寫成的 property |
|---|---|---|
| 空影像（rows 或 cols 為 0、data 為 NULL）會 ASSERT 或碰到資料 | 4b237f8 | 每個運算對空影像直接返回，不讀寫 data |
| `equalize_hist` 和 OpenCV 的 float32 縮放不一致，同值時應為五成雙 | 4b237f8 | 隨機直方圖下與 float32 參考完全一致 |
| `morph` 的 `i + 16 <= n` 與 `x + r` 在極寬影像上有號溢位（agy 回報） | 4b237f8 | 寬度接近 `INT_MAX` 時邊界計算不溢位 |
| `draw_line` 的 Bresenham 誤差項有號溢位（agy 回報） | 4b237f8 | 端點接近 2^30 時結果與 64 位元參考一致 |
| `flip` 的偏移量用 int | 4b237f8 | 大影像翻轉兩次等於原圖 |
| SIFT 的捨入與 OpenCV 4.10 不一致 | 86f727c | 邊界案例影像與 cv2 完全一致 |

注意：PR #60（fix/review-guards-empty）在 4b237f8 之後只多了 #55 的註解精簡（fd76694 與合併 commit 86a3452），內容是 `.c` 註解刪減、新增 `tools/check_comment_only.sh`，以及 `lint_core.py` 的註解上限從 0.14 改成 0.13。4b237f8 已經是 main 的祖先，合併 #60 不會把這些修正帶回來。而且 #60 和 main 有衝突：`core/filter.c` 與 `core/sift.c` 有內容衝突；`tools/lint_core.py` 在 main 被 revert 刪掉，在 #60 上又被修改。要讓修正回到 main，需要 revert #59 這個 revert，或把修正重新 cherry-pick 成新的 commit。

## 無法轉成函式庫 property 的修正

| 修正 commit | 內容 | 原因 |
|---|---|---|
| 639f29a | 測試裡的 float 參考被編譯器合併成 FMA | 這是測試本身的問題，不是函式庫行為 |
| 2174249 | `check_cross.sh`、CMake、`compare_opencv.py`、Kodak 測試框架的錯誤處理 | 工具與建置流程，不是函式庫的輸入與輸出 |
| 2ab9c0b | SIMD 版本必須和 scalar 版一致 | 已由 `IMPROC_NO_SIMD` 建置執行同一組測試涵蓋 |
| 038e17a | `box_filter` 的 `ksize * ksize` 在 16 位元 int 上溢位 | 只在 16 位元 `int` 上出現，而 AVR 只驗證編譯。在主機上把面積模擬成 int16 截斷後，`box_div` 的迴圈不會結束（60 秒後被中止），測試只會因為 CTest 預設的 1500 秒逾時而失敗。`test_038e17a_constant_image_is_fixed`（常數影像經 box、erode、dilate 後不變，ksize 最大 255）保留為一般的合理性檢查，不算這個 bug 的涵蓋 |
