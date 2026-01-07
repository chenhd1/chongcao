#pragma once
#include "DLPlatform.h"
#include <QProcess>
#include <QFileDialog>
#include <QRegularExpression>
#include <QDesktopServices>
#include <QUrl>
#include <QDir>
#include <QPainter>
#include <QFontMetrics>
#include <QThread>
#include <QStandardItemModel>
#include <qtablewidget.h>
#include <chrono>
#include <algorithm>
#include <stdexcept>
#define TRT_DEPRECATED_API_SILENCE_WARNING
QStandardItemModel* model;
int trainheight=480;
int trainwidth=1054;
int runheight=900;
int runwidth=630;
int rowcount;
// 添加全局变量用于存储固定的颜色信息，增加到15种颜色
QVector<QColor> g_categoryColors = {
    QColor(255, 0, 0),     // 红色
    QColor(0, 180, 0),     // 鲜绿色
    QColor(0, 0, 255),     // 蓝色
    QColor(255, 165, 0),   // 橙色
    QColor(128, 0, 128),   // 紫色
    QColor(0, 0, 0),       // 黑色
    QColor(255, 0, 255),   // 品红色
    QColor(128, 64, 0),    // 棕色
    QColor(255, 255, 0),   // 黄色
    QColor(0, 255, 255),   // 青色
    QColor(192, 192, 192), // 银色
    QColor(220, 20, 60),   // 猩红色
    QColor(0, 128, 255),   // 天蓝色
    QColor(255, 0, 128),   // 玫红色
    QColor(128, 128, 0)    // 橄榄色
};
DLPlatform::~DLPlatform()
{
    if (m_process->state() == QProcess::Running) {
        m_process->terminate();
        m_process->waitForFinished(3000);
    }

    // 停止并清理TensorRT线程
    if (tensorrtThread1) {
        tensorrtThread1->stopThread();
        delete tensorrtThread1;
        tensorrtThread1 = nullptr;
    }
    
    if (tensorrtThread2) {
        tensorrtThread2->stopThread();
        delete tensorrtThread2;
        tensorrtThread2 = nullptr;
    }

}
int index = 0;
std::vector<std::string> imagefile;
std::vector<std::string> GetImages(const std::string& folderPath)
{
    // 获取文件夹中的所有图片
    std::vector<std::string> imageFiles;
    WIN32_FIND_DATAA findData;
    HANDLE hFind = FindFirstFileA((folderPath + "\\*.jpg").c_str(), &findData);
    if (hFind != INVALID_HANDLE_VALUE) {
        do {
            if (!(findData.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
                imageFiles.push_back(folderPath + "\\" + findData.cFileName);
            }
        } while (FindNextFileA(hFind, &findData));
        FindClose(hFind);
    }

    // 查找png文件
    hFind = FindFirstFileA((folderPath + "\\*.png").c_str(), &findData);
    if (hFind != INVALID_HANDLE_VALUE) {
        do {
            if (!(findData.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
                imageFiles.push_back(folderPath + "\\" + findData.cFileName);
            }
        } while (FindNextFileA(hFind, &findData));
        FindClose(hFind);
    }

    // 查找bmp文件
    hFind = FindFirstFileA((folderPath + "\\*.bmp").c_str(), &findData);
    if (hFind != INVALID_HANDLE_VALUE) {
        do {
            if (!(findData.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
                imageFiles.push_back(folderPath + "\\" + findData.cFileName);
            }
        } while (FindNextFileA(hFind, &findData));
        FindClose(hFind);
    }
    cout << "image.size()=" << imageFiles.size() << endl;
    return imageFiles;
}

#include <filesystem> // Ensure this header is included for std::filesystem


// 在构造函数中初始化TensorRT实例
DLPlatform::DLPlatform(QWidget *parent)
    : QMainWindow(parent)
{
    ui.setupUi(this);

    threadPool = new QThreadPool;
    threadPool->setMaxThreadCount(1);
    displayTread = new displayThread(&resultQueue, 1);
    displayTread->start();
    displayTread2 = new displayThread(&resultQueue2, 2);
    displayTread2->start();
 
    timer = new QTimer(this);

    connect(timer, &QTimer::timeout, this, &DLPlatform::onTimeout);

    imagefile = GetImages("F:\\ModelDemo\\Python\\624cut2");

    //loadModel("D:\\DLPlatform\\SaveEngine\\obb.engine");
    ui.runModelButton->setEnabled(true);  // 添加运行模型按钮初始状态
    // 初始化TensorRT推理线程
    QString enginePath1 = "D:\\DLPlatform\\SaveEngine\\obb68.engine";
    QString enginePath2 = "D:\\DLPlatform\\SaveEngine\\obb69.engine";
    
    tensorrtThread1 = new TensorRTThread(&inputQueue, &resultQueue, &Confidence, lastcount, 1, enginePath1);
    tensorrtThread1->start();
    
    tensorrtThread2 = new TensorRTThread(&inputQueue2, &resultQueue2, &Confidence, lastcount, 2, enginePath2);
    tensorrtThread2->start();
    timer->start(10);
    //resize(1280, 800);
    setWindowTitle("虫草计数");
}

void DLPlatform::onTimeout()
{
    if (index >= imagefile.size())
    {
        timer->stop();
        return;
    }
    string imgpath = imagefile[index];
    index++;
    cv::Mat img = cv::imread(imgpath);
    inputQueue.mtx.lock();
    inputQueue.inputqueue.push(img);
    inputQueue.cv.wakeOne();  // 通知显示线程有新数据可用
    inputQueue.mtx.unlock();  // 解锁互斥锁

    //inputQueue2.mtx.lock();
    //inputQueue2.inputqueue.push(img);
    //inputQueue2.cv.wakeOne();  // 通知显示线程有新数据可用
    //inputQueue2.mtx.unlock();  // 解锁互斥锁
    //timer->stop();
}


void DLPlatform::runInference()
{

    // 确保之前的CUDA资源被释放
    //FreeCuda();

    // 记录开始时间
    m_startTime = QDateTime::currentDateTime();
    
    // 清空追踪器计数
    ui.lineEdit->setText("0");     // 相机1计数清零
    ui.lineEdit_2->setText("0");   // 相机2计数清零
    
    // 重置追踪器
    std::vector<uint32_t> resetCount;
    resetCount.push_back(0);

    // 注释掉InitCount()，因为我们已经手动重置了计数
    // InitCount();
    runmode = 1;


    timer->start(10);
   
    ui.runModelButton->setEnabled(false);
    ui.pushButton_3->setEnabled(true); // 启用停止按钮
}
