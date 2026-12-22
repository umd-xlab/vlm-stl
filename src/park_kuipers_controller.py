"""Park–Kuipers pose-following controller adapted from BehAV."""

from dataclasses import dataclass
import math

from geometry_msgs.msg import Pose, Twist

from utils.odometry_utils import euler_from_quaternion, quaternion_from_euler


@dataclass
class EgoPolar:
    """Target pose relative to the robot in egocentric polar coordinates."""

    r: float = 0.0
    delta: float = 0.0
    theta: float = 0.0


@dataclass
class ParkKuipersControllerSettings:
    """Tuning parameters for the waypoint velocity controller.

    Adapted from BehAV's ControlLawSettings.

    K1 controls how strongly the waypoint's desired orientation shapes the
    steering correction. At zero, the controller steers toward the waypoint
    position alone. Higher values give more weight to aligning with the
    desired orientation during the approach. K2 scales the correction for
    heading error.

    BETA scales the speed reduction on turns. LAMBDA is the exponent applied
    to the absolute path curvature in that speed reduction.

    V_MAX sets the maximum forward speed in m/s and also feeds the current
    angular speed limit calculation. V_MIN is the replacement linear speed
    when the computed speed is strictly between V_MIN and zero. The default
    of zero makes that condition inactive.

    R_THRESH is the waypoint distance in meters used to scale the approach
    speed. Inside that distance, the distance-based speed cap decreases
    linearly toward zero.
    """

    K1: float = 1
    K2: float = 3
    BETA: float = 1
    LAMBDA: float = 1
    V_MAX: float = 1.0
    V_MIN: float = 0.0
    R_THRESH: float = 0.05


class ParkKuipersController:
    """Pose-following velocity controller adapted from BehAV.

    The steering equation follows Jong Jin Park and Benjamin Kuipers,
    "A Smooth Control Law for Graceful Motion of Differential Wheeled
    Mobile Robots in 2D Environment," ICRA 2011, equation (13).
    https://web.eecs.umich.edu/~kuipers/papers/Park-icra-11.pdf

    BehAV implementation
    https://github.com/GAMMA-UMD-Outdoor-Navigation/BehAV/blob/main/planning/behav-planner.py
    """
    def __init__(self, settings: ParkKuipersControllerSettings | None = None):
        self.settings = settings if settings is not None else ParkKuipersControllerSettings()

    @staticmethod
    def mod(x, y):
        """Core logic unchanged from BehAV."""
        m = x - y * math.floor(x / y)
        if y > 0:
            if m >= y:
                return 0
            if m < 0:
                if y + m == y:
                    return 0
                else:
                    return y + m
        else:
            if m <= y:
                return 0
            if m > 0:
                if y + m == y:
                    return 0
                else:
                    return y + m
        return m

    def update_k1_k2(self, k1, k2):
        """Core logic unchanged from BehAV."""
        self.settings.K1 = k1
        self.settings.K2 = k2

    def wrap_pos_neg_pi(self, angle):
        """Core logic unchanged from BehAV."""
        return self.mod(angle + math.pi, 2 * math.pi) - math.pi

    def get_ego_distance(self, current_pose, current_goal_pose):
        """Core logic unchanged from BehAV."""
        dx = current_goal_pose.position.x - current_pose.pose.pose.position.x
        dy = current_goal_pose.position.y - current_pose.pose.pose.position.y
        return math.sqrt(dx**2 + dy**2)

    def convert_to_egopolar(self, current_state, current_goal_pose):
        """
        Converts a goal position from Cartesian coordinates (in the odom frame) to egocentric polar coordinates (in the robot's frame).
        ego: from the perspective of the robot (self)
        polar: using polar coordinates like distance/radius and angle/heading
        

        Inputs:
        current_state: The current position and orientation of the robot in the world frame (as a list [x, y, yaw]).
        current_goal_pose: The goal position and orientation in the world frame (as a Pose object).

        Outputs:
        coords: An instance of EgoPolar that contains the goal's position in the robot's frame.

        Core logic unchanged from BehAV.
        """
        coords = EgoPolar()
        
        # Compute the difference in x and y between the current state and the goal
        dx = float(current_goal_pose.position.x) - float(current_state[0])
        dy = float(current_goal_pose.position.y) - float(current_state[1])
        
        # Compute the heading to the goal
        obs_heading = math.atan2(dy, dx)
        current_yaw = float(current_state[2])
        
        # Convert quaternion orientation of the goal to yaw angle
        goal_yaw = euler_from_quaternion([
            float(current_goal_pose.orientation.x),
            float(current_goal_pose.orientation.y),
            float(current_goal_pose.orientation.z),
            float(current_goal_pose.orientation.w)
        ])[2]
        
        # Calculate the polar coordinates relative to the robot
        coords.r = math.sqrt(dx**2 + dy**2)
        coords.delta = self.wrap_pos_neg_pi(current_yaw - obs_heading)
        coords.theta = self.wrap_pos_neg_pi(goal_yaw - obs_heading)

        return coords
    
    def convert_from_egopolar(self, current_state, current_goal_coords):
        """
        Converts a goal position from egocentric polar coordinates (relative to the robot's frame) back to Cartesian coordinates (in the odom frame).

        Inputs:
        current_state: The current position and orientation of the robot in the world frame (as a list [x, y, yaw]).
        current_goal_coords: The goal position in egocentric polar coordinates (as an EgoPolar object).

        Outputs:
        current_goal_pose: The goal's position and orientation in Cartesian coordinates (as a Pose object).

        Core logic unchanged from BehAV.
        """
        
        current_yaw = float(current_state[2])

        current_goal_pose = Pose()
        
        # Calculate the Cartesian x, y position from polar coordinates
        current_goal_pose.position.x = float(current_state[0]) + float(current_goal_coords.r) * math.cos(current_yaw - float(current_goal_coords.delta))
        current_goal_pose.position.y = float(current_state[1]) + float(current_goal_coords.r) * math.sin(current_yaw - float(current_goal_coords.delta))
        current_goal_pose.position.z = 0.0  # Assuming the goal is in the 2D plane

        # Calculate the quaternion orientation from yaw angles
        quaternion = quaternion_from_euler(0, 0, current_yaw - float(current_goal_coords.delta) + float(current_goal_coords.theta))
        current_goal_pose.orientation.x = float(quaternion[0])
        current_goal_pose.orientation.y = float(quaternion[1])
        current_goal_pose.orientation.z = float(quaternion[2])
        current_goal_pose.orientation.w = float(quaternion[3])

        return current_goal_pose
    

    def get_kappa(self, current_ego_goal, k1, k2):
        """Core logic unchanged from BehAV."""
        kappa = (-1 / current_ego_goal.r) * (
            k2 * (current_ego_goal.delta - math.atan(-1 * k1 * current_ego_goal.theta)) +
            (1 + k1 / (1 + k1**2 * current_ego_goal.theta**2)) * math.sin(current_ego_goal.delta)
        )
        return kappa

    def get_linear_vel(self, kappa, current_ego_goal, vMax):
        """Core logic unchanged from BehAV."""
        lin_vel = min(self.settings.V_MAX / self.settings.R_THRESH * current_ego_goal.r,
                      self.settings.V_MAX / (1 + self.settings.BETA * abs(kappa)**self.settings.LAMBDA)) #original
        # lin_vel= self.settings.V_MAX / (1 + self.settings.BETA * abs(kappa)**self.settings.LAMBDA)

        if self.settings.V_MIN < lin_vel < 0.00:
            lin_vel = self.settings.V_MIN

        return lin_vel

    @staticmethod
    def calc_sigmoid(time_tau):
        """Core logic unchanged from BehAV."""
        sigma = 1.02040816 * (1 / (1 + math.exp(-9.2 * (time_tau - 0.5))) - 0.01)
        if sigma > 1:
            sigma = 1
        elif sigma < 0:
            sigma = 0
        return sigma
    
    def get_velocity_command(self, state, goal, vMax, k1=None, k2=None):
        """Core logic unchanged from BehAV."""
        if k1 is None:
            k1 = self.settings.K1
        if k2 is None:
            k2 = self.settings.K2
        if vMax is None:
            vMax = self.settings.V_MAX

        #get intermediate goal coord to polar coord w.r.t. robot
        goal_coords = self.convert_to_egopolar(state, goal)
        return self._get_velocity_command(goal_coords, k1, k2, vMax)


    def _get_velocity_command(self, goal_coords, k1, k2, vMax):
        """Core logic unchanged from BehAV."""
        cmd_vel = Twist()
        kappa = self.get_kappa(goal_coords, k1, k2)
        cmd_vel.linear.x = self.get_linear_vel(kappa, goal_coords, vMax)
        cmd_vel.angular.z = kappa * cmd_vel.linear.x

        R_SPEED_LIMIT = self.settings.V_MAX - 0.1  # Assuming R_SPEED_LIMIT is equal to V_MAX

        if abs(cmd_vel.angular.z) > R_SPEED_LIMIT:
            cmd_vel.angular.z = math.copysign(R_SPEED_LIMIT, cmd_vel.angular.z)
            cmd_vel.linear.x = cmd_vel.angular.z / kappa

        return cmd_vel
