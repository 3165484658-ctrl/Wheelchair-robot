/**
 * ROS2 Humble IMU Driver Node for IM948 sensor
 * Uses direct Linux termios serial I/O - no libserial dependency
 */
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <std_msgs/msg/string.hpp>

#include <fcntl.h>
#include <termios.h>
#include <unistd.h>
#include <errno.h>
#include <cstring>

#include "imu_driver/im948_CMD.h"

#define comPort "/dev/ttyUSB0" // default serial port

// Global serial port file descriptor for UART_Write callback
static int g_serial_fd = -1;

int UART_Write(const U8 *buf, int Len)
{
    if (g_serial_fd < 0) return -1;
    return write(g_serial_fd, buf, Len);
}

class ImuDriverNode : public rclcpp::Node
{
public:
    ImuDriverNode()
    : Node("imu_driver_node"), serial_fd_(-1)
    {
        // Declare parameters with defaults
        this->declare_parameter<std::string>("port", comPort);
        this->declare_parameter<int>("baudrate", 115200);
        this->declare_parameter<std::string>("frame_id", "imu_link");

        // Create publisher for IMU data
        imu_pub_ = this->create_publisher<sensor_msgs::msg::Imu>("imu_data_raw", 20);

        // Create subscription for sending commands to the sensor
        cmd_sub_ = this->create_subscription<std_msgs::msg::String>(
            "imuSendCmd", 10,
            std::bind(&ImuDriverNode::cmd_callback, this, std::placeholders::_1));

        // Register publisher and UART write function with the protocol library
        im948_set_publisher(imu_pub_);
        im948_set_uart_write(UART_Write);

        // Open serial port
        std::string port = this->get_parameter("port").as_string();
        int baud = this->get_parameter("baudrate").as_int();

        if (!openSerial(port, baud))
        {
            RCLCPP_ERROR_STREAM(this->get_logger(), "Failed to open serial port: " << port);
            rclcpp::shutdown();
            return;
        }

        g_serial_fd = serial_fd_;
        RCLCPP_INFO_STREAM(this->get_logger(), "Serial Port initialized on " << port << " at " << baud << " baud");

        // Initialize the IM948 sensor
        initSensor();
    }

    ~ImuDriverNode()
    {
        closeSerial();
    }

    void processSerialData()
    {
        if (serial_fd_ < 0) return;

        unsigned char tmpdata[4096];
        int n = read(serial_fd_, tmpdata, sizeof(tmpdata));
        if (n > 0)
        {
            total_bytes_ += n;
            total_reads_++;
            // 每秒打印一次统计
            auto now = this->now();
            if ((now - last_debug_time_).seconds() >= 1.0)
            {
                RCLCPP_INFO(this->get_logger(),
                    "Serial: %d bytes/read avg, %d total reads, %d bytes in last sec",
                    (total_reads_ > 0) ? total_bytes_ / total_reads_ : 0,
                    total_reads_, total_bytes_);
                total_bytes_ = 0;
                total_reads_ = 0;
                last_debug_time_ = now;
            }
            for (int i = 0; i < n; i++)
            {
                Cmd_GetPkt(tmpdata[i]);
            }
        }
    }

private:
    int serial_fd_;
    int total_bytes_ = 0;
    int total_reads_ = 0;
    rclcpp::Time last_debug_time_ = rclcpp::Time(0, 0, RCL_ROS_TIME);
    rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr imu_pub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr cmd_sub_;

    static speed_t baudToSpeed(int baudrate)
    {
        switch (baudrate)
        {
        case 9600:    return B9600;
        case 19200:   return B19200;
        case 38400:   return B38400;
        case 57600:   return B57600;
        case 115200:  return B115200;
        case 230400:  return B230400;
        case 460800:  return B460800;
        case 921600:  return B921600;
        default:      return B115200;
        }
    }

    bool openSerial(const std::string &port, int baudrate)
    {
        serial_fd_ = open(port.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
        if (serial_fd_ < 0)
        {
            RCLCPP_ERROR_STREAM(this->get_logger(),
                "Cannot open " << port << ": " << strerror(errno));
            return false;
        }

        struct termios options;
        tcgetattr(serial_fd_, &options);

        speed_t speed = baudToSpeed(baudrate);
        cfsetispeed(&options, speed);
        cfsetospeed(&options, speed);

        // 8N1, no hardware flow control
        options.c_cflag &= ~PARENB;
        options.c_cflag &= ~CSTOPB;
        options.c_cflag &= ~CSIZE;
        options.c_cflag |= CS8;
        options.c_cflag &= ~CRTSCTS;
        options.c_cflag |= (CLOCAL | CREAD);

        // Raw input
        options.c_lflag &= ~(ICANON | ECHO | ECHOE | ISIG);
        // Raw output
        options.c_oflag &= ~OPOST;

        // Disable software flow control
        options.c_iflag &= ~(IXON | IXOFF | IXANY);

        // Set read timeout: 1 decisecond (100ms)
        options.c_cc[VMIN]  = 0;
        options.c_cc[VTIME] = 1;

        tcsetattr(serial_fd_, TCSANOW, &options);

        // Flush any stale data
        tcflush(serial_fd_, TCIOFLUSH);

        return true;
    }

    void closeSerial()
    {
        if (serial_fd_ >= 0)
        {
            close(serial_fd_);
            serial_fd_ = -1;
            g_serial_fd = -1;
        }
    }

    void initSensor()
    {
        /**
         * 设置设备参数
         *   Cmd_ReportTag 功能订阅标识:
         *     0x0002: 含重力加速度
         *     0x0004: 角速度
         *     0x0020: 四元数
         *     0x0026 = 0x0002 | 0x0004 | 0x0020
         */
        RCLCPP_INFO(this->get_logger(), "Configuring IM948 sensor...");
        Cmd_12(5, 255, 0,  0, 2, 60, 1, 3, 5, 0x0026); // 1. 设置参数
        Cmd_03();  // 2. 唤醒传感器
        Cmd_19();  // 3. 开启数据主动上报
        RCLCPP_INFO(this->get_logger(), "IM948 sensor configured and reporting");
    }

    void cmd_callback(const std_msgs::msg::String::SharedPtr msg)
    {
        RCLCPP_INFO_STREAM(this->get_logger(), "Received command: " << msg->data);
        im948_ctl = msg->data.c_str()[0];
        im948_test();
    }
};

int main(int argc, char *argv[])
{
    setlocale(LC_ALL, ""); // encoding for Chinese output

    rclcpp::init(argc, argv);

    auto node = std::make_shared<ImuDriverNode>();

    // Poll serial data at 200Hz
    rclcpp::Rate loop_rate(200);
    while (rclcpp::ok())
    {
        node->processSerialData();
        rclcpp::spin_some(node);
        loop_rate.sleep();
    }

    rclcpp::shutdown();
    return 0;
}
