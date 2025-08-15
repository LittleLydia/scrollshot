import os
import sys
import time

import cv2
import numpy as np


METHOD = cv2.TM_CCORR_NORMED # TM_SQDIFF_NORMED, TM_CCORR_NORMED, TM_CCOEFF_NORMED


def to_cv_format(data):
    """
    Convert numpy arrays to OpenCV-compatible CV_8U format.
    
    This function handles data type conversion, value clipping, and normalization
    to ensure the output is compatible with OpenCV operations like cv2.imwrite().
    
    Args:
        data: numpy array with image data (any numeric type)
        
    Returns:
        numpy array in uint8 format with values in 0-255 range
    """
    # Convert to float for processing to avoid integer overflow issues
    data_float = data.astype(np.float64)
    
    # Check if values are outside the standard 0-255 range
    min_val = data_float.min()
    max_val = data_float.max()
    
    if min_val < 0 or max_val > 255:
        # Normalize to 0-255 range if values are outside standard range
        if max_val > min_val:  # Avoid division by zero
            data_float = (data_float - min_val) * 255.0 / (max_val - min_val)
        else:
            # All values are the same, set to middle gray
            data_float = np.full_like(data_float, 128.0)
    
    # Clip values to ensure they're within 0-255 range
    data_float = np.clip(data_float, 0, 255)
    
    # Convert to uint8 (CV_8U format)
    return data_float.astype(np.uint8)


def unique(p, dash='-'):
    '''命名唯一文件名'''
    root, ext = os.path.splitext(p)
    n = 0
    while os.path.exists(p):
        n += 1
        p = '%s%s%d%s' % (root, dash, n, ext)
    return p


def diff(arr1, arr2): # for test
    '''比较两数组之间的差异'''
    result = []
    for n, (a1, a2) in enumerate(zip(arr1, arr2)):
        if a1 != a2:
            result.append(f'{n:3}: {a1:3}, {a2:3}')
    return '\n'.join(result)


def imshow(img, delay=50, title=''): # for test
    '''显示图像'''
    cv2.imshow(title, img)
    cv2.waitKey(delay)


def imsave(file): # for test
    '''保存视频所有帧为图片'''
    folder = os.path.splitext(file)[0]
    os.makedirs(folder, exist_ok=True)
    for n, img in enumerate(imiter(file)):
        cv2.imwrite(f'{folder}/img_{n:04}.png', img)


def imiter(file, st=None, ed=None):
    '''封装的视频读取迭代器'''
    cap = cv2.VideoCapture(file)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f'视频总帧数: {total_frames}')
    frame_idx = 0
    while cap.isOpened():
        ret, img = cap.read()
        if not ret:
            cap.release()
            return
        frame_idx += 1
        # print(f'当前帧数: {frame_idx}')
        if frame_idx == total_frames - 1:
             # 最后一帧：从 st 截到末尾
            print(f'最后一帧: {frame_idx}')
            last_frame = img[st:]
#            cv2.imwrite("last_frame.jpg", last_frame)  # 保存最后一帧
            yield last_frame
            # yield img[st:]
        else:
            yield img[st:ed]


def repeat(file):
    '''计算视频中存在变化的区域起止范围'''
    data = []
    # imsave(file)
    for img in imiter(file):
        h, w, n = img.shape
        data.append(img.reshape((h, -1)).mean(1))
    data = np.array(data)
    var = data.var(0)
    where = np.where(var > var.mean())[0]
    return where.min(), where.max() + 1


def match(image, templ, method):
    th, tw = templ.shape[:2]
    result = cv2.matchTemplate(image, templ, method)
    result2 = (result - result.min()) / (result.max() - result.min())
    # imshow(np.tile(result2, 150)) # for debug
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
    return min_loc if method == cv2.TM_SQDIFF_NORMED else max_loc


def offset(img1, img2):
    '''计算两张图片的平移偏移量'''
    img2 = img2[100:-img2.shape[0]//2] # 搜寻范围
    dh = match(img1, img2, METHOD)
    return dh[1] - 100


def validate_gaps(gaps, max_image_height=None, apply_smoothing=False):
    """
    Validate gap values to ensure they are within reasonable bounds.
    
    This function checks gap values for outliers and extreme values. Smoothing
    is optional and disabled by default to preserve image sharpness.
    
    Args:
        gaps: List or array of gap values from gap calculations
        max_image_height: Maximum expected image height for bounds checking (optional)
        apply_smoothing: Whether to apply smoothing (default: False to preserve sharpness)
        
    Returns:
        numpy array of validated gap values
    """
    if not gaps:
        return np.array([])
    
    gaps_array = np.array(gaps, dtype=np.float64)
    original_gaps = gaps_array.copy()
    
    # Basic bounds checking - gaps should be positive for downward scrolling
    # Allow some negative values for upward movement but limit extreme values
    min_reasonable_gap = -50  # Allow small upward movements
    max_reasonable_gap = max_image_height if max_image_height else 200  # Default max gap
    
    # Additional safety check: if max_image_height is provided, limit gaps to reasonable fraction
    if max_image_height:
        max_reasonable_gap = min(max_reasonable_gap, max_image_height // 2)
    
    # Identify outliers using interquartile range method
    if len(gaps_array) > 4:  # Need sufficient data for quartile calculation
        q1 = np.percentile(gaps_array, 25)
        q3 = np.percentile(gaps_array, 75)
        iqr = q3 - q1
        
        # Handle case where all values are the same (IQR = 0)
        if iqr == 0:
            # Use standard deviation as fallback
            std_dev = np.std(gaps_array)
            mean_gap = np.mean(gaps_array)
            outlier_lower = mean_gap - 3 * std_dev
            outlier_upper = mean_gap + 3 * std_dev
        else:
            # Define outlier bounds (more conservative for outlier detection)
            outlier_lower = q1 - 3.0 * iqr  # More conservative
            outlier_upper = q3 + 3.0 * iqr  # More conservative
        
        # Apply more restrictive bounds
        outlier_lower = max(outlier_lower, min_reasonable_gap)
        outlier_upper = min(outlier_upper, max_reasonable_gap)
    else:
        # For small datasets, use simple bounds
        outlier_lower = min_reasonable_gap
        outlier_upper = max_reasonable_gap
    
    # Identify outliers - only replace truly extreme values
    outlier_mask = (gaps_array < outlier_lower) | (gaps_array > outlier_upper)
    
    # Replace outliers with median value (only if there are actual outliers)
    if np.any(outlier_mask):
        median_gap = np.median(gaps_array[~outlier_mask]) if np.any(~outlier_mask) else np.median(gaps_array)
        # Ensure median is also within bounds
        median_gap = np.clip(median_gap, min_reasonable_gap, max_reasonable_gap)
        gaps_array[outlier_mask] = median_gap
        print(f"Warning: Replaced {np.sum(outlier_mask)} outlier gap values with median ({median_gap:.1f})")
    
    # Apply smoothing only if explicitly requested (disabled by default to preserve sharpness)
    if apply_smoothing and len(gaps_array) > 2:
        # Use a very conservative smoothing approach
        smoothed = np.copy(gaps_array)
        for i in range(1, len(gaps_array) - 1):
            # Only smooth if the current value is very different from neighbors
            neighbors_avg = (gaps_array[i-1] + gaps_array[i+1]) / 2
            if abs(gaps_array[i] - neighbors_avg) > 5:  # Only smooth significant differences
                smoothed[i] = (gaps_array[i] + neighbors_avg) / 2  # Gentle smoothing
        gaps_array = smoothed
    
    # Final bounds checking to ensure no gaps exceed image dimensions
    gaps_array = np.clip(gaps_array, min_reasonable_gap, max_reasonable_gap)
    
    # Check for extreme changes that might indicate calculation errors
    if len(gaps_array) > 1:
        gap_changes = np.abs(np.diff(gaps_array))
        max_change = np.max(gap_changes)
        if max_change > max_reasonable_gap * 0.5:  # Large sudden changes are suspicious
            print(f"Warning: Large gap changes detected (max change: {max_change:.1f})")
    
    # Validate that we have reasonable gaps for video processing
    if len(gaps_array) > 0:
        mean_gap = np.mean(gaps_array)
        if mean_gap < 0:
            print(f"Warning: Average gap is negative ({mean_gap:.1f}), video may be scrolling upward")
        elif mean_gap == 0:
            print("Warning: All gaps are zero, video may have minimal movement")
    
    return gaps_array.astype(np.int32)


def calc(file, st=None, ed=None, enable_smoothing=False):
    '''计算纵向滚动视频的逐帧偏移量'''
    gaps = []
    image_height = None
    
    for n, img2 in enumerate(imiter(file, st, ed)):
        if n == 0:
            # Store image height for validation bounds
            image_height = img2.shape[0]
        if n:
            dh = offset(img1, img2)
            gaps.append(dh)
        img1 = img2
    
    # Validate gaps before returning (smoothing disabled by default for better image quality)
    validated_gaps = validate_gaps(gaps, image_height, apply_smoothing=enable_smoothing)
    return validated_gaps.tolist()
    # return gaps


def join_bottom_fixed(file, gaps, st=None, ed=None):
    '''修复版本：滚动拼接到图片底部'''
    all_imgs = list(imiter(file, st, ed))  # 获取所有帧

    last_static_frame = all_imgs[-1]
                        
                        # 保存最后一帧用于调试
    # debug_filename = unique(file.rsplit('.')[0] + '_last_static_frame.jpg')
    # cv2.imwrite(debug_filename, last_static_frame)
    # print(f"最终静态帧已保存为: {debug_filename}")
    
    if not all_imgs or not gaps:
        return all_imgs[0] if all_imgs else None
    
    print(f"总帧数: {len(all_imgs)}, gaps数量: {len(gaps)}")
    
    # 从第一帧开始
    data = all_imgs[0].copy()
    
    # 找到最后一个有运动的gap位置
    last_nonzero_idx = -1
    for i in reversed(range(len(gaps))):
        if gaps[i] > 0:
            last_nonzero_idx = i
            break
    
    print(f"最后一个运动gap索引: {last_nonzero_idx}")
    
    # 处理每个gap和对应的帧
    # gaps[i] 表示从 all_imgs[i] 到 all_imgs[i+1] 的移动量
    for i, gap in enumerate(gaps):
        if gap > 0:
            current_frame = all_imgs[i + 1]  # gap[i] 对应的目标帧
            
            if i == last_nonzero_idx:
                # 这是最后一个有运动的gap
                print(f"处理最后运动帧，gap={gap}")
                print(f"处理最后运动帧，height={current_frame.shape[0]}")
                data = np.concatenate([data, current_frame[ed-st:]])

                # debug_filename = unique(file.rsplit('.')[0] + '_final_static_frame.jpg')
                # cv2.imwrite(debug_filename, current_frame)
                
                # 检查是否有静态帧
                if i + 1 < len(gaps):  # 还有后续的gaps
                    remaining_gaps = gaps[i + 1:]
                    if all(g == 0 for g in remaining_gaps):
                        # 后面都是静态帧，取最后一帧（完整的最终状态）
                        final_static_frame = all_imgs[-1]
                        
                        # 保存最后一帧用于调试
                        # debug_filename = unique(file.rsplit('.')[0] + '_final_static_framexx.jpg')
                        # cv2.imwrite(debug_filename, final_static_frame)
                        # print(f"最终静态帧已保存为: {debug_filename}")
                        
                        print(f"添加最终静态帧")
                        
                        # 关键修复：计算静态帧中未被包含的新内容
                        # 当前data的高度表示已经拼接的内容
                        current_height = data.shape[0]
                        
                        # 静态帧显示完整页面，我们需要找出还没拼接的部分
                        # 假设静态帧的底部包含了最终的完整内容
                        # 我们需要添加从当前位置到页面底部的所有内容
                        
                        # 方法：直接添加静态帧的底部部分（避免重复）
                        # 估算需要添加的高度（这里可能需要调整）
                        additional_height = final_static_frame.shape[0] - gap
                        print(f"")
                        if additional_height > 0:
                            additional_content = final_static_frame[-additional_height:]
                            # data = np.concatenate([data, additional_content])
                            print(f"添加了 {additional_height} 像素的额外内容")
                        
                        break
            else:
                # 正常情况：添加帧的底部部分
                data = np.concatenate([data, current_frame[current_frame.shape[0] - gap:]])
    
    return data


def join_bottom(file, gaps, st=None, ed=None): # TODO 只能<向下>拼接
    '''滚动拼接到图片底部 - 使用修复版本'''
    return join_bottom_fixed(file, gaps, st, ed)


def join_avg_safe(file, gaps, st=None, ed=None):
    '''加权拼贴图像 - 安全版本，处理除零错误'''
    imgs = imiter(file, st, ed)
    first_img = next(imgs).astype(np.int16)
    
    # Convert remaining images to list for better handling
    img_list = list(imgs)
    
    # Find the last frame with non-zero gap
    last_nonzero_idx = -1
    for i in reversed(range(len(gaps))):
        if gaps[i] > 0:
            last_nonzero_idx = i
            break
    
    # Calculate total height needed
    total_gap_height = sum(g for g in gaps if g > 0)
    
    # Check if we need to add extra space for the final static content
    extra_height = 0
    if last_nonzero_idx >= 0:
        remaining_gaps = gaps[last_nonzero_idx+1:]
        if remaining_gaps and all(g == 0 for g in remaining_gaps):
            # There are static frames after the last movement
            # We need to add the bottom part of the static frame as new content
            last_gap = gaps[last_nonzero_idx]
            # Add the complete static frame to ensure we capture the full final page
            # The static frame shows the complete final page state
            extra_height = first_img.shape[0]  # Add complete static frame
    
    total_height = first_img.shape[0] + total_gap_height + extra_height
    
    # Allocate space
    data = np.concatenate([first_img, np.zeros((total_height - first_img.shape[0], *first_img.shape[1:]), np.int16)])
    weight = np.zeros_like(data)
    height = data.shape[0]
    pos = 0
    
    # Store original pixel values for fallback
    original_data = data.copy()
    
    for n, (img, gap) in enumerate(zip(img_list, gaps)):
        if gap > 0:
            pos += gap
            # Ensure we don't exceed the allocated space
            end_pos = min(height, pos + img.shape[0])
            img_slice = img[:end_pos-pos] if end_pos > pos else img[:0]
            
            if img_slice.shape[0] > 0:  # Only process if there's content to add
                data[pos:end_pos] += img_slice
                weight[pos:end_pos] += np.ones_like(img_slice)
            
            # Special handling for the last moving frame
            if n == last_nonzero_idx:
                # Add the remaining content from the static frame
                remaining_gaps = gaps[n+1:]
                if remaining_gaps and all(g == 0 for g in remaining_gaps):
                    # 找到第一个静态帧（通常就是下一帧）
                    first_static_idx = n + 1
                    if first_static_idx < len(img_list):
                        static_frame = img_list[first_static_idx]  # 第一个静态帧
                        print(f"检测到静态帧，将完整静态帧加权拼接到长图")
                        
                        # 关键修复：直接拼接完整的静态帧
                        additional_start = pos + img.shape[0]
                        bottom_content_height = static_frame.shape[0]
                        additional_end = min(height, additional_start + bottom_content_height)
                        
                        if additional_end > additional_start:
                            content_to_add = additional_end - additional_start
                            # 直接取完整的静态帧内容
                            static_slice = static_frame[:content_to_add]
                            data[additional_start:additional_end] += static_slice
                            # 关键修复：同步更新权重数组，确保静态帧内容不会被后续裁剪掉
                            weight[additional_start:additional_end] += np.ones_like(static_slice)
        # Skip frames with gap=0 as they contain no new content
    
    # Trim the result to remove unused space at the end
    # 修复：更安全的裁剪逻辑，确保不会误删有效内容
    if np.any(weight > 0):
        # 找到最后一个有权重的行位置
        weight_rows = np.any(weight > 0, axis=(1, 2)) if len(weight.shape) == 3 else np.any(weight > 0, axis=1)
        if np.any(weight_rows):
            last_content_pos = np.max(np.where(weight_rows)[0]) + 1
            data = data[:last_content_pos]
            weight = weight[:last_content_pos]
        # 如果没有找到有效权重，保持原始大小（安全措施）
    
    # Create mask for areas with non-zero weights
    non_zero_mask = weight > 0
    
    # Initialize result with original data
    result = data.copy()
    
    # Only perform division where weights are non-zero
    result[non_zero_mask] = data[non_zero_mask] // weight[non_zero_mask]
    
    return result


def join_avg(file, gaps, st=None, ed=None):
    '''加权拼贴图像 - 保持向后兼容性，内部调用安全版本'''
    return join_avg_safe(file, gaps, st, ed)




def debug_static_frames(file, st=None, ed=None):
    '''调试函数：分析静态帧的位置和内容'''
    gaps = calc(file, st, ed)
    print(f"Gaps: {gaps}")
    
    # 找到最后一个有变化的帧位置
    last_nonzero_idx = -1
    for i in reversed(range(len(gaps))):
        if gaps[i] > 0:
            last_nonzero_idx = i
            break
    
    print(f"最后一个运动帧索引: {last_nonzero_idx}")
    
    if last_nonzero_idx >= 0:
        remaining_gaps = gaps[last_nonzero_idx+1:]
        if remaining_gaps and all(g == 0 for g in remaining_gaps):
            print(f"检测到 {len(remaining_gaps)} 个静态帧")
            print(f"第一个静态帧索引: {last_nonzero_idx + 1}")
        else:
            print("没有检测到静态帧")
    else:
        print("所有帧都是静态的")


def save_last_frame(file, st=None, ed=None):
    '''保存视频的最后一帧或最后的静态帧'''
    gaps = calc(file, st, ed)
    
    # 找到最后一个有变化的帧位置
    last_nonzero_idx = -1
    for i in reversed(range(len(gaps))):
        if gaps[i] > 0:
            last_nonzero_idx = i
            break
    
    imgs = list(imiter(file, st, ed))
    
    if last_nonzero_idx >= 0:
        # 检查是否有静态帧
        remaining_gaps = gaps[last_nonzero_idx+1:]
        if remaining_gaps and all(g == 0 for g in remaining_gaps):
            # 有静态帧，保存最后的静态帧
            last_frame = imgs[-1]  # 最后一帧（静态帧）
            frame_type = "static"
        else:
            # 没有静态帧，保存最后一个有变化的帧
            last_frame = imgs[last_nonzero_idx + 1]  # +1 因为gaps比imgs少一个
            frame_type = "last_moving"
    else:
        # 所有帧都没有变化，保存最后一帧
        last_frame = imgs[-1]
        frame_type = "final"
    
    # 生成文件名
    base_name = file.rsplit('.')[0]
    file_name = unique(f'{base_name}_last_frame_{frame_type}.jpg')
    
    # 保存图片
    cv2.imwrite(file_name, last_frame)
    print(f'已保存最后帧: {file_name} (类型: {frame_type})')
    return file_name


def save_all_static_frames(file, st=None, ed=None):
    '''保存所有静态帧（从开始没有变化的帧开始）'''
    gaps = calc(file, st, ed)
    
    # 找到最后一个有变化的帧位置
    last_nonzero_idx = -1
    for i in reversed(range(len(gaps))):
        if gaps[i] > 0:
            last_nonzero_idx = i
            break
    
    if last_nonzero_idx >= 0:
        remaining_gaps = gaps[last_nonzero_idx+1:]
        if remaining_gaps and all(g == 0 for g in remaining_gaps):
            # 有静态帧
            imgs = list(imiter(file, st, ed))
            static_start_idx = last_nonzero_idx + 2  # +2 因为gaps比imgs少一个，且要从下一帧开始
            
            base_name = file.rsplit('.')[0]
            saved_files = []
            
            for i, img in enumerate(imgs[static_start_idx:], static_start_idx):
                file_name = unique(f'{base_name}_static_frame_{i:04d}.jpg')
                cv2.imwrite(file_name, img)
                saved_files.append(file_name)
            
            print(f'已保存 {len(saved_files)} 个静态帧')
            return saved_files
        else:
            print('视频中没有静态帧')
            return []
    else:
        print('视频中所有帧都是静态的')
        # 保存所有帧
        imgs = list(imiter(file, st, ed))
        base_name = file.rsplit('.')[0]
        saved_files = []
        
        for i, img in enumerate(imgs):
            file_name = unique(f'{base_name}_all_static_{i:04d}.jpg')
            cv2.imwrite(file_name, img)
            saved_files.append(file_name)
        
        print(f'已保存所有 {len(saved_files)} 帧（全部静态）')
        return saved_files


def video2picture(file):
    '''视频转长图并自动保存'''
    # if not 'easy':
    #     gaps = calc(file)
    #     data = join_bottom(file, gaps)

    # else:
    st, ed = repeat(file)
        # st, ed = (None, None)
    print('st, ed =', (st, ed))
    print(f'裁剪区域: 从第{st}行到第{ed}行')
    if st is not None and ed is not None:
        print(f'裁剪后的高度: {ed - st} 像素')
    else:
        print('没有裁剪，使用完整帧')
    gaps = calc(file, st, ed)
    print('gaps =', gaps)

        # if 'avg':
    # data = join_avg(file, gaps, st, ed)
        # else:
    data = join_bottom(file, gaps, st, ed)

    file2 = unique(file.rsplit('.')[0] + '.jpg')
    cv2.imwrite(file2, data)


if __name__ == '__main__':
    '''带参数打开视频作为输入'''
    video_file = 'Aug5.MP4'
    
    # 调试静态帧信息
    # debug_static_frames(video_file)
    
    # # 测试不同的拼接方法
    # st, ed = repeat(video_file)
    # gaps = calc(video_file, st, ed)
    
    
    print("\n=== 测试原始拼接方法 ===")
    # 转换视频为长图
    video2picture(video_file)
    
    # 保存最后一帧
    # save_last_frame(video_file)
    
    # 可选：保存所有静态帧（如果需要的话，取消注释）
    # save_all_static_frames(video_file)
    
#    video2picture('video2.mp4')
