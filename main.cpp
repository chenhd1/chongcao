#include "DLPlatform.h"
#include <qfile.h>
#include <QtWidgets/QApplication>
#include "windows.h"
int main(int argc, char *argv[])
{
    SetConsoleOutputCP(CP_UTF8);
    QApplication a(argc, argv);
    QFile file("Integrid.qss");
    file.open(QFile::ReadOnly);
    QString styleSheet{ (file.readAll()) };

    //setup stylesheet
    a.setStyleSheet(styleSheet);
    DLPlatform w;
    //w.show();
    w.showMaximized();
    return a.exec();
}
