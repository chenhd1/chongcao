#include "ObjectTracker.h"
#include <algorithm>
#include <cmath>
#include <QDebug>

// TrackedObject实现
TrackedObject::TrackedObject(const Detection& detection, int track_id)
    : m_trackId(track_id)
    , m_currentDetection(detection)
    , m_predictedDetection(detection)
    , m_state(TrackState::New)
    , m_age(1)
    , m_hitStreak(1)
    , m_timeSinceUpdate(0)
    , m_velocity(0.0f, 0.0f)
    , m_position(detection.x, detection.y)
{
}

void TrackedObject::update(const Detection& detection) {
    // 更新位置和速度
    cv::Point2f newPosition(detection.x, detection.y);
    m_velocity = newPosition - m_position;
    m_position = newPosition;
    
    // 更新检测结果
    m_currentDetection = detection;
    m_predictedDetection = detection;
    
    // 更新状态
    markHit();
    m_state = TrackState::Tracked;
}

void TrackedObject::predict() {
    // 简单的线性预测
    m_predictedDetection.x = m_position.x + m_velocity.x;
    m_predictedDetection.y = m_position.y + m_velocity.y;
    
    // 更新预测位置
    m_position.x = m_predictedDetection.x;
    m_position.y = m_predictedDetection.y;
}

// ObjectTracker实现
ObjectTracker::ObjectTracker(int max_age, int min_hits, float iou_threshold)
    : m_nextTrackId(1)
    , m_maxAge(max_age)
    , m_minHits(min_hits)
    , m_iouThreshold(iou_threshold)
    , m_frameCount(0)
{
}

ObjectTracker::~ObjectTracker() {
    reset();
}

std::vector<TrackedObject> ObjectTracker::update(const std::vector<Detection>& detections) {
    m_frameCount++;
    
    // 预测所有跟踪对象的位置
    for (auto& track : m_tracks) {
        track->predict();
    }
    
    // 数据关联
    std::vector<std::pair<int, int>> matches;
    std::vector<int> unmatched_detections;
    std::vector<int> unmatched_tracks;
    
    associateDetectionsToTracks(detections, matches, unmatched_detections, unmatched_tracks);
    
    // 更新匹配的跟踪对象
    updateMatchedTracks(detections, matches);
    
    // 处理未匹配的跟踪对象
    handleUnmatchedTracks(unmatched_tracks);
    
    // 创建新的跟踪对象
    createNewTracks(detections, unmatched_detections);
    
    // 移除死亡的跟踪对象
    removeDeadTracks();
    
    // 返回活跃的跟踪对象
    return getActiveTracks();
}

std::vector<TrackedObject> ObjectTracker::getActiveTracks() const {
    std::vector<TrackedObject> activeTracks;
    
    for (const auto& track : m_tracks) {
        if (track->getState() == TrackState::Tracked && 
            track->getHitStreak() >= m_minHits) {
            activeTracks.push_back(*track);
        }
    }
    
    return activeTracks;
}

int ObjectTracker::getActiveTrackCount() const {
    int count = 0;
    for (const auto& track : m_tracks) {
        if (track->getState() == TrackState::Tracked && 
            track->getHitStreak() >= m_minHits) {
            count++;
        }
    }
    return count;
}

void ObjectTracker::reset() {
    m_tracks.clear();
    m_nextTrackId = 1;
    m_frameCount = 0;
}

float ObjectTracker::calculateRotatedIoU(const Detection& det1, const Detection& det2) {
    try {
        // 将检测框转换为OpenCV的RotatedRect格式
        cv::RotatedRect rect1(cv::Point2f(det1.x, det1.y), cv::Size2f(det1.w, det1.h), det1.angle * 180.0f / CV_PI);
        cv::RotatedRect rect2(cv::Point2f(det2.x, det2.y), cv::Size2f(det2.w, det2.h), det2.angle * 180.0f / CV_PI);
        
        // 计算交集
        std::vector<cv::Point2f> intersection;
        int result = cv::rotatedRectangleIntersection(rect1, rect2, intersection);
        
        if (result == cv::INTERSECT_NONE || intersection.empty()) {
            return 0.0f;
        }
        
        // 计算交集面积
        float intersection_area = cv::contourArea(intersection);
        
        // 计算两个旋转矩形的面积
        float area1 = rect1.size.width * rect1.size.height;
        float area2 = rect2.size.width * rect2.size.height;
        
        // 计算并集面积
        float union_area = area1 + area2 - intersection_area;
        
        if (union_area <= 0) {
            return 0.0f;
        }
        
        return intersection_area / union_area;
    }
    catch (const std::exception& e) {
        return 0.0f;
    }
}

void ObjectTracker::associateDetectionsToTracks(const std::vector<Detection>& detections,
                                               std::vector<std::pair<int, int>>& matches,
                                               std::vector<int>& unmatched_detections,
                                               std::vector<int>& unmatched_tracks) {
    matches.clear();
    unmatched_detections.clear();
    unmatched_tracks.clear();
    
    if (m_tracks.empty()) {
        // 如果没有跟踪对象，所有检测都是未匹配的
        for (int i = 0; i < detections.size(); ++i) {
            unmatched_detections.push_back(i);
        }
        return;
    }
    
    if (detections.empty()) {
        // 如果没有检测，所有跟踪对象都是未匹配的
        for (int i = 0; i < m_tracks.size(); ++i) {
            unmatched_tracks.push_back(i);
        }
        return;
    }
    
    // 计算IoU矩阵
    std::vector<std::vector<float>> iou_matrix(m_tracks.size(), std::vector<float>(detections.size(), 0.0f));
    
    for (int i = 0; i < m_tracks.size(); ++i) {
        for (int j = 0; j < detections.size(); ++j) {
            iou_matrix[i][j] = calculateRotatedIoU(m_tracks[i]->getCurrentDetection(), detections[j]);
        }
    }
    
    // 简单的贪心匹配算法
    std::vector<bool> track_matched(m_tracks.size(), false);
    std::vector<bool> det_matched(detections.size(), false);
    
    // 按IoU从大到小排序进行匹配
    std::vector<std::tuple<float, int, int>> iou_list;
    for (int i = 0; i < m_tracks.size(); ++i) {
        for (int j = 0; j < detections.size(); ++j) {
            if (iou_matrix[i][j] > m_iouThreshold) {
                iou_list.push_back(std::make_tuple(iou_matrix[i][j], i, j));
            }
        }
    }
    
    std::sort(iou_list.begin(), iou_list.end(), std::greater<std::tuple<float, int, int>>());
    
    for (const auto& item : iou_list) {
        int track_idx = std::get<1>(item);
        int det_idx = std::get<2>(item);
        
        if (!track_matched[track_idx] && !det_matched[det_idx]) {
            matches.push_back(std::make_pair(track_idx, det_idx));
            track_matched[track_idx] = true;
            det_matched[det_idx] = true;
        }
    }
    
    // 收集未匹配的跟踪对象和检测
    for (int i = 0; i < m_tracks.size(); ++i) {
        if (!track_matched[i]) {
            unmatched_tracks.push_back(i);
        }
    }
    
    for (int i = 0; i < detections.size(); ++i) {
        if (!det_matched[i]) {
            unmatched_detections.push_back(i);
        }
    }
}

void ObjectTracker::createNewTracks(const std::vector<Detection>& detections,
                                  const std::vector<int>& unmatched_detections) {
    for (int det_idx : unmatched_detections) {
        auto newTrack = std::make_unique<TrackedObject>(detections[det_idx], m_nextTrackId++);
        m_tracks.push_back(std::move(newTrack));
    }
}

void ObjectTracker::updateMatchedTracks(const std::vector<Detection>& detections,
                                      const std::vector<std::pair<int, int>>& matches) {
    for (const auto& match : matches) {
        int track_idx = match.first;
        int det_idx = match.second;
        m_tracks[track_idx]->update(detections[det_idx]);
    }
}

void ObjectTracker::handleUnmatchedTracks(const std::vector<int>& unmatched_tracks) {
    for (int track_idx : unmatched_tracks) {
        m_tracks[track_idx]->incrementAge();
        
        if (m_tracks[track_idx]->getTimeSinceUpdate() > m_maxAge) {
            m_tracks[track_idx]->setState(TrackState::Lost);
        }
    }
}

void ObjectTracker::removeDeadTracks() {
    auto it = std::remove_if(m_tracks.begin(), m_tracks.end(),
        [this](const std::unique_ptr<TrackedObject>& track) {
            return track->getState() == TrackState::Lost && 
                   track->getTimeSinceUpdate() > m_maxAge;
        });
    
    m_tracks.erase(it, m_tracks.end());
}