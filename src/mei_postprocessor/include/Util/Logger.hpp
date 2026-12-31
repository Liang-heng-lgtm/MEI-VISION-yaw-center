#pragma once

#include <iostream>
#include <fstream>
#include <fmt/core.h>
using namespace fmt;
#include <chrono>

/**
 * @brief 日志记录类
 * @details 用于记录程序运行过程中的信息，包括信息类型、时间、内容等，支持输出到终端以及写入log.txt文件
*/
class Logger {
private:
	std::ofstream outStream_;
	std::string infoTypeName_[5] = {"", "[Info]", "[Warning]", "[Error]", "[Debug]"};

	Logger();

public:
	enum InfoType {
		NONE = 0,
		INFO = 1,
		WARNING = 2,
		ERROR = 3,
		DEBUG = 4
	};

	Logger(const Logger &) = delete;

	Logger &operator=(const Logger &) = delete;

	static Logger &getInstance();

	void writeMsg(int infoType, const std::string &message, bool consoleIO);

	~Logger();
};